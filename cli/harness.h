/* harness.h: agent-harness and store-operations commands of the xksm CLI (see harness.c). */
#ifndef XKSM_CLI_HARNESS_H
#define XKSM_CLI_HARNESS_H

#include "xksm.h"

#include <stddef.h>

/* Resolve default store path ($XKSM_STORE, else $XKSM_HOME/.index/agents.xksm, else
 * ~/XKS-memories/.index/agents.xksm). If create_dirs != 0, creates parent dirs mode 0700. */
int xksm_cli_default_store(char *out, size_t cap, int create_dirs);

int xksm_cli_hook(const char *harness);
int xksm_cli_turn(int argc, char **argv);
int xksm_cli_context(int argc, char **argv);
int xksm_cli_transcripts(int argc, char **argv);
int xksm_cli_sessions(const char *harness);
int xksm_cli_forget(const char *harness, const char *session);
int xksm_cli_pause(const char *harness, const char *arg);
int xksm_cli_mcp(const char *harness);
int xksm_cli_mirror(void);
int xksm_cli_verify(void);
int xksm_cli_backup(int argc, char **argv);
int xksm_cli_restore(int argc, char **argv);
int xksm_cli_export(int argc, char **argv);
int xksm_cli_doctor(void);
int xksm_cli_setup(int argc, char **argv);

#endif
