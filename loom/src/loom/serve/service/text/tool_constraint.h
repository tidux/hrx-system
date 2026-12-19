// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_TOOL_CONSTRAINT_H_
#define LOOM_SERVE_SERVICE_TEXT_TOOL_CONSTRAINT_H_

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"
#include "loom/serve/service/text/model.h"

#ifdef __cplusplus
extern "C" {
#endif

// Protocol resource bound for declared parameters on one function tool.
#define LOOM_SERVE_TEXT_TOOL_CONSTRAINT_MAX_PARAM_COUNT 1024

// Wire-format framing for structured tool calls. The state machine tracks
// decoded byte prefixes across arbitrary BPE token boundaries, supporting both
// single special-token delimiters (such as <tool_call> / </tool_call>) and
// multi-token delimiter sequences (such as <arg_key> or <parameter=).
typedef struct loom_serve_text_tool_syntax_t {
  // Delimiter opening a tool call (e.g. "<tool_call>").
  iree_string_view_t call_open;
  // Delimiter separating a tool name from the first argument key.
  iree_string_view_t name_to_key;
  // Delimiter closing a zero-argument tool call directly after the tool name.
  iree_string_view_t name_to_close;
  // Delimiter separating an argument key from its value.
  iree_string_view_t key_to_value;
  // Delimiter closing an argument value.
  iree_string_view_t value_close;
  // Delimiter after value_close starting another argument key.
  iree_string_view_t after_value_to_key;
  // Delimiter after value_close closing the tool call.
  iree_string_view_t after_value_to_close;
} loom_serve_text_tool_syntax_t;

// GLM / Laguna XML framing:
// <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>
loom_serve_text_tool_syntax_t loom_serve_text_tool_syntax_glm(void);

// Qwen XML framing:
// <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
loom_serve_text_tool_syntax_t loom_serve_text_tool_syntax_qwen_xml(void);

// Immutable decoded-vocabulary index shared read-only across concurrent
// sessions of one model. Each active token ID maps to its decoded UTF-8 byte
// spelling (preserving special-token spellings verbatim).
typedef struct loom_serve_text_tool_vocab_t loom_serve_text_tool_vocab_t;

// Builds a decoded-vocabulary index once from |tokenizer|. |eos_token| is
// excluded from constrained structural masks and verification stop lists.
iree_status_t loom_serve_text_tool_vocab_create(
    const iree_tokenizer_t* tokenizer, int32_t eos_token,
    iree_allocator_t host_allocator, loom_serve_text_tool_vocab_t** out_vocab);
void loom_serve_text_tool_vocab_free(loom_serve_text_tool_vocab_t* vocab);

iree_host_size_t loom_serve_text_tool_vocab_capacity(
    const loom_serve_text_tool_vocab_t* vocab);
iree_host_size_t loom_serve_text_tool_vocab_mask_words(
    const loom_serve_text_tool_vocab_t* vocab);

// Active state of a per-request tool-call constraint tracker.
typedef enum loom_serve_text_tool_constraint_state_e {
  // Outside a tool call (free-form text or reasoning); unconstrained.
  LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE = 0,
  // Matching a declared tool name followed by name_to_key or name_to_close.
  LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME = 1,
  // Matching a declared parameter key of the active tool followed by
  // key_to_value.
  LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY = 2,
  // Inside an argument value; unconstrained until value_close.
  LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE = 3,
  // Immediately after value_close; constrained to after_value_to_key or
  // after_value_to_close.
  LOOM_SERVE_TEXT_TOOL_CONSTRAINT_AFTER_ARG_VALUE = 4,
} loom_serve_text_tool_constraint_state_t;

// Per-request schema-driven tool-call constraint state machine.
// Borrows |vocab| for its lifetime; owns extracted schema names and bounded
// match buffers.
typedef struct loom_serve_text_tool_constraint_t
    loom_serve_text_tool_constraint_t;

// Parses declared function names and parameters.properties keys from an OpenAI
// tools JSON array. Empty or tool-less declarations initialize an inert
// unconstrained tracker. |vocab| must outlive the returned tracker.
iree_status_t loom_serve_text_tool_constraint_create(
    const loom_serve_text_tool_vocab_t* vocab,
    loom_serve_text_tool_syntax_t syntax, iree_string_view_t tools_json,
    iree_allocator_t host_allocator,
    loom_serve_text_tool_constraint_t** out_constraint);
void loom_serve_text_tool_constraint_free(
    loom_serve_text_tool_constraint_t* constraint);

// Resets the tracker to IDLE for a fresh generation.
void loom_serve_text_tool_constraint_reset(
    loom_serve_text_tool_constraint_t* constraint);

// Current structural phase.
loom_serve_text_tool_constraint_state_t loom_serve_text_tool_constraint_state(
    const loom_serve_text_tool_constraint_t* constraint);

// True when the next decode step should run single-step with a vocabulary
// bitmask; false when the span can run unconstrained (including speculative
// drafting with verification stops).
bool loom_serve_text_tool_constraint_is_constrained(
    const loom_serve_text_tool_constraint_t* constraint);

// Returns single-token speculative verification stops appropriate for the
// current unconstrained phase (for example <tool_call> in IDLE, or
// </arg_value> / </tool_call> in ARG_VALUE). Returns an empty stop set while
// constrained or when no delimiter is a single non-EOS vocabulary token.
loom_serve_text_verification_stops_t
loom_serve_text_tool_constraint_verification_stops(
    const loom_serve_text_tool_constraint_t* constraint);

// Advances the tracker with |count| newly committed token IDs in emission
// order.
iree_status_t loom_serve_text_tool_constraint_consume(
    loom_serve_text_tool_constraint_t* constraint, iree_host_size_t count,
    const int32_t* token_ids);

// Populates |mask_words| (capacity |mask_word_capacity| >=
// loom_serve_text_tool_vocab_mask_words(vocab)) when the tracker is in a
// constrained phase and writes |out_mask| referencing |mask_words|.
// Sets *out_constrained=false and *out_mask={NULL, 0} when unconstrained.
// Guarantees *out_mask has at least one allowed bit whenever *out_constrained
// is true.
iree_status_t loom_serve_text_tool_constraint_fill_mask(
    loom_serve_text_tool_constraint_t* constraint, uint32_t* mask_words,
    iree_host_size_t mask_word_capacity, loom_serve_text_token_mask_t* out_mask,
    bool* out_constrained);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_TOOL_CONSTRAINT_H_
