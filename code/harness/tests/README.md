# Runner tests without Astra (2026-11-19)
`converse.py --model script` with these canned replies, against the real locked sandbox (dummy random weights then
present, removed afterwards). No model call.

| Script | What it checks | Result |
|---|---|---|
| t1_complete | two code blocks run, outputs sent back as "OUTPUT of run k of at most N", then a final reply | COMPLETE, 2 blocks |
| t2_noblock | no block and no final reply, twice | reminder sent once, then STOPPED |
| t3_forbidden | sandbox output contains a project word | INVALID, output NOT sent |
| t4_twoblocks | two blocks in one reply | reminder, then continues normally |
| t5_blockcap | cap 2 blocks, a 3rd block asked | STOPPED at the cap |
| t6_toolcall | a tool item in the event stream | INVALID |
| t7_block_and_final | a block and a final reply in one message | reminder, then COMPLETE |
| t8_wrongweights | sandbox holds other files than expected | INVALID before any turn |

Not testable without a model call: continuing the Codex thread (`codex exec resume`), the weekly-limit reading from
Codex's live session record, and the session-record audit over several turns. These are exercised first in the pilot.
