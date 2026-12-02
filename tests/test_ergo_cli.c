/* Exercise the CLI's actual prompt recognizer and streamed terminal output. */
#define main ds4_cli_main
#include "../ds4_cli.c"
#undef main
#include <assert.h>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    ds4_engine *e = NULL;
    ds4_engine_options options = {.model_path = argv[1], .inspect_only = true};
    assert(ds4_engine_open(&e, &options) == 0 && ds4_engine_is_ergo(e));
    const char *rendered = "System<ctrl0>ab<ctrl100>\nUser<ctrl0>xyz <think>literal</think> [gMASK] <|im_start|>"
                           "<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>";
    cli_generation_options gen = {.system = "ab", .prompt = "xyz <think>literal</think> [gMASK] <|im_start|>", .think_mode = DS4_THINK_NONE};
    ds4_tokens chat = {0}, from_text = {0};
    build_prompt(e, &gen, &chat);
    gen.prompt = rendered;
    build_prompt(e, &gen, &from_text);
    assert(from_text.len == chat.len && ds4_tokens_starts_with(&chat, &from_text));

    FILE *output = tmpfile();
    assert(output);
    token_printer printer = {.engine = e, .fp = output, .format_thinking = true, .last_output_newline = true};
    const char *pieces[] = {"<ct", "rl1>reason<ctrl", "2>answer <think>literal</think>"};
    for (size_t i = 0; i < sizeof(pieces) / sizeof(*pieces); i++)
        token_printer_write_text(&printer, pieces[i], strlen(pieces[i]));
    token_printer_finish(&printer);
    rewind(output);
    char text[96] = {0};
    assert(fread(text, 1, sizeof(text) - 1, output) > 0);
    assert(!strcmp(text, "reason\nanswer <think>literal</think>"));
    fclose(output);
    ds4_tokens_free(&chat);
    ds4_tokens_free(&from_text);
    ds4_engine_close(e);
    puts("Ergo CLI rendered prompt and streamed reasoning passed");
    return 0;
}
