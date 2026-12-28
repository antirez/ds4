# m1max: the engine for DeepSeek V4.1 Flash 1214 on an M1 Max with 64 GB

`make deepseek-setup` in the directory above builds it and fetches its model pack; the page above says how to use it. It is made for one model, one pack and one machine and reads no other file.

| File | What it is |
| --- | --- |
| `ds4_agent.c` | the agent: one thread, one loop that hears keys, the script that runs and the engine; its instructions stand in `system_text` |
| `hands.c`, `names.py`, `says.sh`, `look.js`, `sheet.py` | the commands the model writes in its scripts (read, search, edit, insert, move, replace, write, finish), the check of a changed file, and text out of PDFs, pictures, web pages and tables |
| `ds4_server.c` | the server: chat, completions, responses, messages, models, count of tokens; one thread, conversations go on where their state ended |
| `ds4_cli.c` | one prompt, one answer |
| `ds4.c`, `ds4_marks.h`, `ds4_copy_index.h` | the model's graph, the draft model, the draw, and the books on repetition that let it leave a circle |
| `ds4_metal.m`, `engine.metal` | the graphics part: experts in memory, what is read from the SSD and when, the kernels |
| `ds4_engram.c` | the n-gram tables, row by row from the SSD |
| `ds4_kvstore.c` | conversations on the SSD (`~/.ds4`) |
| `pack_options.inc`, `renewal_profile.inc`, `lanes.txt` | the settings the pack was measured with |
| `setup.py`, `MANIFEST` | the files of the pack, their sizes and SHA-256 |

**Exit codes.** 75: the engine already runs in another window. 77: too little memory to start. 76: it ended itself because the Mac was running out of memory.

**Memory.** Experts take what other programs leave, at most 4,100 of them (36.5 GB); under pressure they are given back, down to 2,077 (18.5 GB). The measurements were made with a higher limit for what the graphics part may hold; it lasts until the next restart, and without it the engine takes fewer experts:

```sh
sudo sysctl -w iogpu.wired_limit_mb=59808 vm.global_user_wire_limit=58497454571 vm.user_wire_limit=58497454571
```
