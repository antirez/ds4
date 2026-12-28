#ifndef DS4_TOOL_TEXT_H
#define DS4_TOOL_TEXT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define DS41_STRING_EXAMPLE \
    "For example, pass the string `<b>hi</b>` to argument body like this\n" \
    "<｜DSML｜ parameter name=\"body\" string=\"true\"><b>hi</b></｜DSML｜ parameter>\n" \
    "Use string=\"false\" for JSON. For a literal </｜DSML｜ parameter> inside a string, " \
    "write &lt;/｜DSML｜ parameter>. Escape that spelling as &amp;lt;/｜DSML｜ parameter>. Copy all other characters exactly.\n"

#define DS41_ACTION_POLICY "Pursue the user's actual outcome. Take reversible steps now. " \
        "Use failures to correct the work and continue. Preserve existing callers unless the user requests a change. " \
        "Run the requested check and verify through a real caller. Checks you changed cannot establish success alone. Choose extra steps for a specific unresolved risk. Once done, state the result, evidence and any remaining issue briefly unless asked for detail. " \
        "Preparation authorizes reversible work only. Finish it. Before any irreversible action require an explicit request for that action from the user. Otherwise show the prepared result and ask. "

/* Tool bodies are not HTML. Escape only their own closing delimiter and
 * spellings that would otherwise collide with that escape. */
static inline bool ds4_tool_text_escaped_close(const char *s, const char *end) {
    if (*s != '&') return false;
    s++;
    while (!strncmp(s, "amp;", 4)) s += 4;
    return !strncmp(s, "lt;", 3) && !strncmp(s + 3, end + 1, strlen(end + 1));
}

static inline bool ds4_tool_text_needs_escape(const char *s, const char *end) {
    return !strncmp(s, end, strlen(end)) || ds4_tool_text_escaped_close(s, end);
}

#endif
