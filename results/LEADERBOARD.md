# DeepHaul leaderboard

Mean Haul / UB_market over the maps of a round (each map has equal weight; repeat games are averaged
within a map first), ± one standard error. Written by `python pilot/rescore.py`; the numbers are those of
`results/published_table.json`. "Maps" and "Games" below 16 or below a multiple of 16 mark an incomplete
cohort.

## Round 2 (16 maps, sealed before any model played; now opened)

| # | Setup | Maps | Games | Arrived | Haul / UB_market | Mean Haul |
|---:|---|---:|---:|---:|---:|---:|
| 1 | GPT-6.2 Astra · high · Codex CLI · fullclock1 | 16 | 32 | 31 | 0.566 ± 0.037 | 13,506 |
| 2 | GPT-6.2 Astra · high · Codex CLI · clock1 | 16 | 32 | 31 | 0.502 ± 0.042 | 11,848 |
| 3 | GPT-6.2 Astra · xhigh · Codex CLI | 16 | 32 | 29 | 0.398 ± 0.058 | 9,531 |
| 4 | GPT-6.2 Astra · high · Codex CLI · hold1 | 16 | 32 | 32 | 0.397 ± 0.040 | 8,911 |
| 5 | Claude Fable 5.2 · high · Claude CLI | 16 | 32 | 32 | 0.349 ± 0.037 | 7,238 |
| 6 | GPT-6.2 Astra · high · Codex CLI | 16 | 32 | 31 | 0.327 ± 0.047 | 7,294 |
| 7 | GPT-6.2 Sol · xhigh · Codex CLI | 16 | 32 | 32 | 0.267 ± 0.044 | 6,301 |
| 8 | Claude Opus 5.5 · xhigh · Claude CLI | 16 | 32 | 32 | 0.210 ± 0.032 | 4,828 |
| 9 | GPT-6.2 Astra · medium · Codex CLI | 16 | 32 | 29 | 0.203 ± 0.034 | 4,227 |
| 10 | GPT-6.2 Sol · high · Codex CLI | 16 | 32 | 31 | 0.176 ± 0.025 | 3,831 |
| 11 | GPT-6.2 Astra · low · Codex CLI | 16 | 32 | 27 | 0.157 ± 0.036 | 3,006 |
| 12 | acceptance · default · scripted bot | 16 | 16 | 13 | 0.114 ± 0.035 | 2,252 |
| 13 | GPT-6 Astra · high · Codex CLI | 16 | 32 | 31 | 0.101 ± 0.027 | 2,229 |
| 14 | perplexity/deepseek-v4.1-flash · high · Perplexity API | 16 | 32 | 24 | 0.047 ± 0.017 | 1,157 |
| 15 | perplexity/deepseek-v4.1-flash · xhigh · Perplexity API | 16 | 32 | 24 | 0.032 ± 0.010 | 741 |
| 16 | Claude Opus 5.5 · high · Claude CLI | 16 | 32 | 31 | 0.030 ± 0.006 | 768 |
| 17 | perplexity/glm-5.3-flash · high · Perplexity API | 16 | 32 | 10 | 0.030 ± 0.011 | 809 |
| 18 | perplexity/deepseek-v4.1-flash · medium · Perplexity API | 16 | 32 | 21 | 0.028 ± 0.010 | 748 |
| 19 | Claude Sonnet 5.5 · high · Claude CLI | 16 | 32 | 12 | 0.004 ± 0.001 | 99 |
| 20 | perplexity/deepseek-v4.1-flash · low · Perplexity API | 16 | 16 | 8 | 0.004 ± 0.002 | 110 |
| 21 | Claude Opus 5.5 · low · Claude CLI | 16 | 16 | 2 | 0.001 ± 0.001 | 60 |

## Round 1 (16 development maps)

| # | Setup | Maps | Games | Arrived | Haul / UB_market | Mean Haul |
|---:|---|---:|---:|---:|---:|---:|
| 1 | GPT-6.2 Astra · high · Codex CLI · fullclock1 | 16 | 32 | 27 | 0.457 ± 0.067 | 14,605 |
| 2 | GPT-6.2 Astra · xhigh · Codex CLI | 16 | 32 | 30 | 0.410 ± 0.051 | 11,778 |
| 3 | Claude Fable 5.2 · high · Claude CLI | 16 | 32 | 32 | 0.350 ± 0.034 | 9,205 |
| 4 | GPT-6.2 Astra · high · Codex CLI | 16 | 32 | 32 | 0.322 ± 0.033 | 8,103 |
| 5 | GPT-6.2 Astra · high · Codex CLI · nonotes1 | 16 | 16 | 14 | 0.301 ± 0.051 | 9,195 |
| 6 | GPT-6.2 Sol · high · Codex CLI · advisor:S_sol62 | 16 | 16 | 15 | 0.269 ± 0.057 | 8,272 |
| 7 | GPT-6.2 Sol · high · Codex CLI · advisor:A_sol62 | 16 | 16 | 16 | 0.264 ± 0.051 | 7,270 |
| 8 | GPT-6.2 Sol · xhigh · Codex CLI | 16 | 16 | 16 | 0.234 ± 0.054 | 7,075 |
| 9 | GPT-6.2 Astra · high · Codex CLI · journal1 | 16 | 16 | 12 | 0.222 ± 0.043 | 5,089 |
| 10 | GPT-6.2 Astra · medium · Codex CLI | 16 | 32 | 26 | 0.197 ± 0.022 | 5,130 |
| 11 | GPT-6.2 Astra · low · Codex CLI | 16 | 32 | 28 | 0.152 ± 0.030 | 4,811 |
| 12 | Claude Opus 5.5 · high · Claude CLI · fullclock1 | 16 | 16 | 15 | 0.151 ± 0.035 | 4,940 |
| 13 | acceptance · default · scripted bot | 16 | 16 | 13 | 0.137 ± 0.032 | 4,745 |
| 14 | GPT-6 Astra · xhigh · Codex CLI | 16 | 16 | 16 | 0.135 ± 0.027 | 4,038 |
| 15 | GPT-6.2 Sol · high · Codex CLI | 16 | 32 | 30 | 0.098 ± 0.020 | 2,471 |
| 16 | GPT-6 Astra · high · Codex CLI | 16 | 32 | 30 | 0.060 ± 0.016 | 1,348 |
| 17 | Claude Haiku 5.5 · xhigh · Anthropic API | 16 | 16 | 4 | 0.047 ± 0.025 | 1,344 |
| 18 | perplexity/glm-5.3-flash · high · Perplexity API | 16 | 16 | 6 | 0.041 ± 0.019 | 1,445 |
| 19 | GPT-6.1 Terra · high · Codex CLI · advisor:A_terra61 | 16 | 16 | 7 | 0.037 ± 0.016 | 1,256 |
| 20 | GPT-6.1 Sol · high · Codex CLI | 16 | 32 | 22 | 0.033 ± 0.013 | 1,192 |
| 21 | Claude Opus 5.5 · high · Claude CLI · notes10000 | 16 | 16 | 15 | 0.032 ± 0.008 | 917 |
| 22 | GPT-6.1 Terra · high · Codex CLI | 16 | 32 | 18 | 0.029 ± 0.009 | 1,077 |
| 23 | Claude Opus 5.5 · high · Claude CLI | 16 | 32 | 32 | 0.024 ± 0.004 | 651 |
| 24 | Claude Haiku 5.5 · high · Anthropic API | 16 | 16 | 9 | 0.023 ± 0.013 | 730 |
| 25 | deepseek/deepseek-v4.1-flash · high · OpenRouter API | 16 | 16 | 8 | 0.019 ± 0.007 | 650 |
| 26 | perplexity/deepseek-v4.1-flash · high · Perplexity API | 16 | 16 | 12 | 0.017 ± 0.005 | 333 |
| 27 | GPT-6.2 Sol · high · OpenAI API | 16 | 16 | 15 | 0.016 ± 0.004 | 394 |
| 28 | GPT-6 Sol · high · Codex CLI | 16 | 32 | 14 | 0.014 ± 0.005 | 473 |
| 29 | Claude Opus 5.5 · high · Claude CLI · nonotes1 | 16 | 16 | 12 | 0.013 ± 0.004 | 368 |
| 30 | Claude Sonnet 5.5 · high · Anthropic API | 16 | 16 | 4 | 0.010 ± 0.008 | 100 |
| 31 | google/gemma-4-31b-it · high · OpenRouter API · gemma_new_budget | 16 | 16 | 1 | 0.010 ± 0.010 | 469 |
| 32 | GPT-5.5 · high · OpenAI API | 10 | 10 | 5 | 0.010 ± 0.006 | 243 |
| 33 | GPT-5.6 Sol · high · Codex CLI · advisor:A_sol56 | 16 | 16 | 6 | 0.007 ± 0.004 | 250 |
| 34 | thinkingmachines/inkling-2-mini · high · OpenRouter API | 16 | 16 | 4 | 0.004 ± 0.002 | 153 |
| 35 | claude-sonnet-5 · high · Anthropic API | 16 | 16 | 1 | 0.002 ± 0.002 | 72 |
| 36 | GPT-5.6 Sol · high · Codex CLI | 16 | 16 | 5 | 0.001 ± 0.001 | 32 |
| 37 | GPT-5.6 Terra · high · Codex CLI | 16 | 16 | 2 | 0.001 ± 0.001 | 37 |
| 38 | GPT-6 Luna · medium · OpenAI API | 16 | 16 | 1 | 0.001 ± 0.001 | 21 |
| 39 | GPT-5 · high · OpenAI API | 16 | 16 | 1 | 0.001 ± 0.001 | 35 |
| 40 | GPT-6 Luna · high · OpenAI API | 16 | 16 | 1 | 0.001 ± 0.001 | 14 |
| 41 | Claude Haiku 5.5 · medium · Anthropic API | 16 | 16 | 1 | 0.000 ± 0.000 | 8 |
| 42 | GPT-6 Luna · xhigh · OpenAI API | 16 | 16 | 1 | 0.000 ± 0.000 | 8 |
| 43 | claude-haiku-4-5-20251001 · high · Anthropic API | 16 | 16 | 0 | 0.000 ± 0.000 | 0 |
| 44 | Claude Haiku 5.5 · low · Anthropic API | 16 | 16 | 0 | 0.000 ± 0.000 | 0 |
| 45 | GPT-5.6 Luna · high · Codex CLI | 16 | 16 | 0 | 0.000 ± 0.000 | 0 |
| 46 | GPT-6 Luna · low · OpenAI API | 16 | 16 | 0 | 0.000 ± 0.000 | 0 |
| 47 | google/gemma-4-31b-it · high · OpenRouter API · gemma_original_budget | 13 | 13 | 0 | 0.000 ± 0.000 | 0 |
| 48 | meta/muse-glimmer-30b · high · OpenRouter API | 16 | 16 | 0 | 0.000 ± 0.000 | 0 |
| 49 | minimax/minimax-m3 · high · OpenRouter API | 4 | 4 | 0 | 0.000 ± 0.000 | 0 |
| 50 | nvidia/nemotron-3-super-120b-a12b · high · OpenRouter API | 16 | 16 | 0 | 0.000 ± 0.000 | 0 |
| 51 | openai/gpt-oss-120b · high · OpenRouter API | 16 | 16 | 0 | 0.000 ± 0.000 | 0 |
| 52 | qwen/qwen3.8-27b · high · OpenRouter API | 16 | 16 | 0 | 0.000 ± 0.000 | 0 |
| 53 | Claude Opus 5.5 · high · Claude CLI · journal1 | 0 | 0 | 0 | n/a | n/a |

Rows read from the summary files: 2195; games in the table: 1627; rows left out: 568 (backend_failure 4, outside_table_folders 69, quota_stop 59, rules_version 417, superseded_in_folder 19).
