# m1max: antirez's agent, server and command line on an engine for DeepSeek V4.1 Flash 1214, for an M1 Max with 64 GB

`make deepseek-setup` in the directory above builds it and fetches its model pack; the page above says how to use it. It is made for one model, one pack and one machine and reads no other file.

| File | What it is |
| --- | --- |
| `ds4_agent.c`, `ds4_server.c`, `ds4_cli.c`, `ds4_help.c`, `ds4_web.c`, `ds4_kvstore.c`, `linenoise.c` | antirez/ds4 as of `f2593ef8`, with `/e5b`, `/vision`, `--trash`, `--skip-negligible` and `--keep-experts` added |
| `trash_rm.c` | the `rm` the model's commands find: it moves files to the Trash |
| `ds4.c`, `ds4_marks.h`, `ds4_copy_index.h` | the model's graph, the draft model, the draw, and the books on repetition that let it leave a circle |
| `ds4_metal.m`, `metal/` | the graphics part: experts in memory, what is read from the SSD and when, the kernels |
| `ds4_engram.c` | the n-gram tables, row by row from the SSD |
| `ds4_pack.c`, `pack_options.inc`, `renewal_profile.inc` | where the pack lies, and the settings it was measured with |
| `setup.py`, `MANIFEST` | the files of the pack and the image encoder, their sizes and SHA-256 |

**Exit codes.** 75: the engine already runs in another window. 77: too little memory to start. 76: it ended itself because the Mac was running out of memory.

**Memory.** Experts take what other programs leave, at most 4,100 of them (36.5 GB); under pressure they are given back, down to 2,077 (18.5 GB). The measurements were made with a higher limit for what the graphics part may hold; it lasts until the next restart, and without it the engine takes fewer experts:

```sh
sudo sysctl -w iogpu.wired_limit_mb=59808 vm.global_user_wire_limit=58497454571 vm.user_wire_limit=58497454571
```
