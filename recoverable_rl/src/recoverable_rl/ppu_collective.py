# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit PPU adapter for Ray collective when vendor CuPy has no NCCL binding.

The upstream dense checkpoint engine still owns topology, buckets and refit.
Only its broadcast/barrier calls use an independent vendor ProcessGroupNCCL;
CuPy-owned buckets are exposed to Torch through DLPack without a host copy.
Load through checkpoint_engine.custom_backend_module, on every participant.
"""

import os
import time
from datetime import timedelta

import ray
import torch
from ray.util.collective import nccl_available, register_collective_backend
from ray.util.collective.collective_group.base_collective_group import BaseGroup


@ray.remote(num_cpus=0)
class _Endpoint:
    def __init__(self, host, port, world_size):
        self.value = (host, port, world_size)

    def get(self):
        return self.value


class PpuTorchCollective(BaseGroup):
    """Only the two operations used by the dense checkpoint engine are supported."""

    def __init__(self, world_size, rank, group_name):
        super().__init__(world_size, rank, group_name)
        self.device = torch.cuda.current_device()
        self.endpoint = None
        timeout = timedelta(seconds=600)
        name = f"recoverable-rl-ppu-collective-{group_name}"
        if rank == 0:
            host = ray.util.get_node_ip_address()
            self.tcp_store = torch.distributed.TCPStore(host, 0, world_size, True, timeout, wait_for_workers=False)
            self.endpoint = _Endpoint.options(name=name).remote(host, self.tcp_store.port, world_size)
        else:
            deadline = time.monotonic() + timeout.total_seconds()
            while True:
                try:
                    endpoint = ray.get_actor(name)
                    break
                except ValueError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("PPU checkpoint rendezvous endpoint was not published") from None
                    time.sleep(0.05)
            host, port, expected = ray.get(endpoint.get.remote(), timeout=max(0.1, deadline - time.monotonic()))
            if expected != world_size:
                raise ValueError("PPU checkpoint rendezvous world size mismatch")
            self.tcp_store = torch.distributed.TCPStore(host, port, world_size, False, timeout)
        self.store = torch.distributed.PrefixStore(group_name, self.tcp_store)
        options = torch.distributed.ProcessGroupNCCL.Options()
        options._timeout = timeout
        self.process_group = torch.distributed.ProcessGroupNCCL(self.store, rank, world_size, options)
        with torch.cuda.device(self.device):
            self.process_group.eager_connect_single_device(torch.device("cuda", self.device))

    @classmethod
    def backend(cls):
        return "NCCL"

    @classmethod
    def check_backend_availability(cls):
        return torch.distributed.is_nccl_available()

    def broadcast(self, tensors, broadcast_options):
        if len(tensors) != 1:
            raise ValueError("PPU checkpoint broadcast expects one tensor")
        with torch.cuda.device(self.device):
            tensor = tensors[0]
            if not isinstance(tensor, torch.Tensor):
                tensor = torch.from_dlpack(tensor)
            if tensor.device != torch.device("cuda", self.device) or not tensor.is_contiguous():
                raise ValueError("PPU checkpoint bucket must be contiguous on the assigned device")
            options = torch.distributed.BroadcastOptions()
            options.rootRank = broadcast_options.root_rank
            options.rootTensor = 0
            self.process_group.broadcast([tensor], options).wait()

    def barrier(self, barrier_options=None):
        with torch.cuda.device(self.device):
            options = torch.distributed.BarrierOptions()
            options.device_ids = [self.device]
            self.process_group.barrier(options).wait()

    def destroy_group(self):
        # Never destroy the actor's default FSDP group or the vLLM TP group.
        if self.process_group is not None:
            self.process_group.abort()
            self.process_group = None
        if self.endpoint is not None:
            ray.kill(self.endpoint, no_restart=True)
            self.endpoint = None
        self.store = self.tcp_store = None

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError("This PPU adapter supports dense checkpoint broadcast/barrier only")

    allreduce = reduce = allgather = reducescatter = send = recv = _unsupported


if os.environ.get("RECOVERABLE_RL_DEVICE") != "ppu":
    raise RuntimeError("Select the PPU image before loading recoverable_rl.ppu_collective")
if not nccl_available():
    register_collective_backend("NCCL", PpuTorchCollective)
