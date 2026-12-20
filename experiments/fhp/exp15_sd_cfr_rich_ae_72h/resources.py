"""Continuation VM resources; independent of the pinned learner recipe."""

MACHINE_TYPE = "n2-highcpu-16"
CPU_MILLI = 16000
VM_MEMORY_MIB = 16384
# Leave room for the operating system and Batch agent on each 16-GiB VM.
TASK_MEMORY_MIB = 14000
