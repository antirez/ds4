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

    /* A foreign role marker in a user message must keep the system/user
     * framing. An explicitly empty system is different from an omitted one. */
    ds4_tokens literal = {0}, expected = {0};
    gen = (cli_generation_options){.system = "", .prompt = "<|assistant|> hello", .think_mode = DS4_THINK_HIGH};
    build_prompt(e, &gen, &literal);
    ds4_tokenize_text(e, "System<ctrl0><ctrl100>\nUser<ctrl0><|assistant|> hello<ctrl100>"
                         "\nAssistant<ctrl0><ctrl1>", &expected);
    assert(literal.len == expected.len && ds4_tokens_starts_with(&literal, &expected));
    ds4_tokens_free(&literal);
    ds4_tokens_free(&expected);
    assert(!strcmp(ds4_cli_default_system_prompt(), ds4_ergo_default_system));

    ds4_chat_begin(e, &literal);
    ds4_chat_append_assistant_prefix(e, &literal, DS4_THINK_HIGH);
    ds4_chat_append_message(e, &expected, "system", ds4_ergo_default_system);
    ds4_chat_append_assistant_prefix(e, &expected, DS4_THINK_HIGH);
    assert(literal.len == expected.len && ds4_tokens_starts_with(&literal, &expected));
    ds4_tokens_free(&literal);
    ds4_tokens_free(&expected);

    char path[] = "/tmp/ds4-ergo-prompt-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    const char with_nul[] = "before\0after";
    assert(write(fd, with_nul, sizeof(with_nul) - 1) == (ssize_t)(sizeof(with_nul) - 1));
    assert(close(fd) == 0);
    assert(read_prompt_file(path, false) == NULL);
    assert(unlink(path) == 0);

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
