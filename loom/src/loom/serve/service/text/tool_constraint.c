// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/tool_constraint.h"

#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "loom/serve/service/text/tool_schemas.h"

enum {
  TOOL_VOCAB_ENTRY_VALID = 1u << 0,
  TOOL_VOCAB_ENTRY_SPECIAL = 1u << 1,
};

typedef struct loom_serve_text_tool_vocab_entry_t {
  uint32_t offset;
  uint32_t length;
  uint8_t flags;
} loom_serve_text_tool_vocab_entry_t;

struct loom_serve_text_tool_vocab_t {
  iree_allocator_t host_allocator;
  iree_host_size_t capacity;
  iree_host_size_t mask_words;
  int32_t eos_token;
  loom_serve_text_tool_vocab_entry_t* entries;
  char* text_data;
  iree_host_size_t text_length;
};

typedef struct loom_serve_text_tool_entry_t {
  iree_host_size_t name_offset;
  iree_host_size_t name_length;
  iree_host_size_t param_begin;
  iree_host_size_t param_count;
  bool has_properties;
} loom_serve_text_tool_entry_t;

typedef struct loom_serve_text_tool_param_t {
  iree_host_size_t offset;
  iree_host_size_t length;
} loom_serve_text_tool_param_t;

struct loom_serve_text_tool_constraint_t {
  iree_allocator_t host_allocator;
  const loom_serve_text_tool_vocab_t* vocab;
  loom_serve_text_tool_syntax_t syntax;
  char* syntax_storage;

  loom_serve_text_tool_entry_t* tools;
  iree_host_size_t tool_count;
  loom_serve_text_tool_param_t* params;
  iree_host_size_t param_count;
  char* name_arena;
  iree_host_size_t name_arena_size;

  int32_t call_open_stop;
  int32_t value_close_stop;
  int32_t value_close_prefix_stop;
  int32_t value_close_end_stop;
  int32_t value_close_bridge_stop;
  int32_t call_close_stop;

  loom_serve_text_tool_constraint_state_t state;
  iree_host_size_t active_tool;
  iree_string_builder_t buffer;
};

loom_serve_text_tool_syntax_t loom_serve_text_tool_syntax_glm(void) {
  return (loom_serve_text_tool_syntax_t){
      .call_open = IREE_SV("<tool_call>"),
      .name_to_key = IREE_SV("<arg_key>"),
      .name_to_close = IREE_SV("</tool_call>"),
      .key_to_value = IREE_SV("</arg_key><arg_value>"),
      .value_close = IREE_SV("</arg_value>"),
      .after_value_to_key = IREE_SV("<arg_key>"),
      .after_value_to_close = IREE_SV("</tool_call>"),
  };
}

loom_serve_text_tool_syntax_t loom_serve_text_tool_syntax_qwen_xml(void) {
  return (loom_serve_text_tool_syntax_t){
      .call_open = IREE_SV("<tool_call>\n<function="),
      .name_to_key = IREE_SV(">\n<parameter="),
      .name_to_close = IREE_SV(">\n</function>\n</tool_call>"),
      .key_to_value = IREE_SV(">\n"),
      .value_close = IREE_SV("\n</parameter>"),
      .after_value_to_key = IREE_SV("\n<parameter="),
      .after_value_to_close = IREE_SV("\n</function>\n</tool_call>"),
  };
}

static iree_status_t loom_serve_text_tool_vocab_decode_single(
    const iree_tokenizer_t* tokenizer, iree_byte_span_t state_storage,
    int32_t token_id, iree_string_builder_t* scratch) {
  iree_string_builder_reset(scratch);
  iree_tokenizer_decode_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_decode_state_initialize(
      tokenizer, IREE_TOKENIZER_DECODE_FLAG_NONE, state_storage, &state));
  iree_status_t status = iree_ok_status();
  iree_host_size_t consumed = 0;
  iree_host_size_t minimum_capacity =
      IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  while (!consumed && iree_status_is_ok(status)) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(scratch, minimum_capacity,
                                                    &text, &capacity);
    iree_host_size_t written = 0;
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_decode_state_feed(
          state, iree_tokenizer_make_token_id_list(&token_id, 1),
          iree_make_mutable_string_view(text, capacity), &consumed, &written);
    }
    if (iree_status_is_ok(status)) {
      iree_string_builder_commit_append(scratch, written);
      if (!consumed && !written) {
        minimum_capacity = capacity + 1;
      }
    }
  }
  bool complete = false;
  minimum_capacity = IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  while (iree_status_is_ok(status) && !complete) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(scratch, minimum_capacity,
                                                    &text, &capacity);
    iree_host_size_t written = 0;
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_decode_state_finalize(
          state, iree_make_mutable_string_view(text, capacity), &written);
      complete = !iree_status_is_resource_exhausted(status);
      if (!complete) {
        iree_status_free(status);
        status = iree_ok_status();
        if (!written) {
          minimum_capacity = capacity + 1;
        }
      }
      if (iree_status_is_ok(status)) {
        iree_string_builder_commit_append(scratch, written);
      }
    }
  }
  iree_tokenizer_decode_state_deinitialize(state);
  return status;
}

iree_status_t loom_serve_text_tool_vocab_create(
    const iree_tokenizer_t* tokenizer, int32_t eos_token,
    iree_allocator_t host_allocator, loom_serve_text_tool_vocab_t** out_vocab) {
  *out_vocab = NULL;
  if (!tokenizer) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tokenizer must not be null");
  }
  const iree_tokenizer_vocab_t* raw_vocab = iree_tokenizer_vocab(tokenizer);
  const iree_host_size_t capacity = iree_tokenizer_vocab_capacity(raw_vocab);
  if (!capacity || capacity > (iree_host_size_t)INT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tokenizer vocabulary capacity %zu is unsupported",
                            capacity);
  }
  loom_serve_text_tool_vocab_t* vocab = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*vocab), (void**)&vocab));
  memset(vocab, 0, sizeof(*vocab));
  vocab->host_allocator = host_allocator;
  vocab->capacity = capacity;
  vocab->mask_words = iree_host_size_ceil_div(capacity, 32);
  vocab->eos_token = eos_token;

  iree_status_t status = iree_allocator_malloc_array(host_allocator, capacity,
                                                     sizeof(*vocab->entries),
                                                     (void**)&vocab->entries);
  iree_byte_span_t state_storage = iree_byte_span_empty();
  if (iree_status_is_ok(status)) {
    memset(vocab->entries, 0, capacity * sizeof(*vocab->entries));
    status = iree_tokenizer_decode_state_calculate_size(
        tokenizer, &state_storage.data_length);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, state_storage.data_length,
                                   (void**)&state_storage.data);
  }

  iree_string_builder_t arena;
  iree_string_builder_initialize(host_allocator, &arena);
  iree_string_builder_t piece;
  iree_string_builder_initialize(host_allocator, &piece);

  for (iree_host_size_t id = 0; id < capacity && iree_status_is_ok(status);
       ++id) {
    const iree_tokenizer_token_attr_t attrs =
        iree_tokenizer_vocab_token_attrs(raw_vocab, (int32_t)id);
    if (iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
      continue;
    }
    const bool is_special =
        iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
    iree_string_view_t decoded = iree_string_view_empty();
    if (is_special) {
      decoded = iree_tokenizer_vocab_token_text(raw_vocab, (int32_t)id);
      if (!decoded.data) {
        continue;
      }
    } else {
      const iree_string_view_t raw =
          iree_tokenizer_vocab_token_text(raw_vocab, (int32_t)id);
      if (!raw.data) {
        continue;
      }
      status = loom_serve_text_tool_vocab_decode_single(
          tokenizer, state_storage, (int32_t)id, &piece);
      if (!iree_status_is_ok(status)) {
        break;
      }
      decoded = iree_string_builder_view(&piece);
    }
    if (arena.size > UINT32_MAX || decoded.size > UINT32_MAX) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "decoded vocabulary exceeds 32-bit offsets");
      break;
    }
    const uint32_t offset = (uint32_t)arena.size;
    status = iree_string_builder_append_string(&arena, decoded);
    if (iree_status_is_ok(status)) {
      vocab->entries[id] = (loom_serve_text_tool_vocab_entry_t){
          .offset = offset,
          .length = (uint32_t)decoded.size,
          .flags = (uint8_t)(TOOL_VOCAB_ENTRY_VALID |
                             (is_special ? TOOL_VOCAB_ENTRY_SPECIAL : 0)),
      };
    }
  }

  iree_string_builder_deinitialize(&piece);
  iree_allocator_free(host_allocator, state_storage.data);
  if (iree_status_is_ok(status)) {
    vocab->text_length = arena.size;
    vocab->text_data = iree_string_builder_take_storage(&arena);
    *out_vocab = vocab;
  } else {
    iree_string_builder_deinitialize(&arena);
    loom_serve_text_tool_vocab_free(vocab);
  }
  return status;
}

void loom_serve_text_tool_vocab_free(loom_serve_text_tool_vocab_t* vocab) {
  if (!vocab) {
    return;
  }
  iree_allocator_t allocator = vocab->host_allocator;
  iree_allocator_free(allocator, vocab->entries);
  iree_allocator_free(allocator, vocab->text_data);
  iree_allocator_free(allocator, vocab);
}

iree_host_size_t loom_serve_text_tool_vocab_capacity(
    const loom_serve_text_tool_vocab_t* vocab) {
  return vocab ? vocab->capacity : 0;
}

iree_host_size_t loom_serve_text_tool_vocab_mask_words(
    const loom_serve_text_tool_vocab_t* vocab) {
  return vocab ? vocab->mask_words : 0;
}

static iree_string_view_t loom_serve_text_tool_vocab_piece(
    const loom_serve_text_tool_vocab_t* vocab, int32_t token_id) {
  if (token_id < 0 || (iree_host_size_t)token_id >= vocab->capacity) {
    return iree_string_view_empty();
  }
  const loom_serve_text_tool_vocab_entry_t entry = vocab->entries[token_id];
  if (!iree_any_bit_set(entry.flags, TOOL_VOCAB_ENTRY_VALID)) {
    return iree_string_view_empty();
  }
  return iree_make_string_view(vocab->text_data + entry.offset, entry.length);
}

// Resolves a delimiter string to a single non-EOS vocabulary token ID if one
// exists, preferring special tokens when multiple IDs share the same spelling.
static int32_t loom_serve_text_tool_vocab_find_exact(
    const loom_serve_text_tool_vocab_t* vocab, iree_string_view_t text) {
  if (!text.size) {
    return -1;
  }
  int32_t fallback = -1;
  for (iree_host_size_t id = 0; id < vocab->capacity; ++id) {
    if ((int32_t)id == vocab->eos_token) {
      continue;
    }
    const loom_serve_text_tool_vocab_entry_t entry = vocab->entries[id];
    if (!iree_any_bit_set(entry.flags, TOOL_VOCAB_ENTRY_VALID) ||
        entry.length != text.size) {
      continue;
    }
    if (memcmp(vocab->text_data + entry.offset, text.data, text.size) == 0) {
      if (iree_any_bit_set(entry.flags, TOOL_VOCAB_ENTRY_SPECIAL)) {
        return (int32_t)id;
      }
      fallback = (int32_t)id;
    }
  }
  return fallback;
}

typedef struct loom_serve_text_tool_param_builder_t {
  iree_allocator_t host_allocator;
  loom_serve_text_tool_param_t* params;
  iree_host_size_t param_count;
  iree_host_size_t param_capacity;
  iree_host_size_t tool_param_count;
  iree_string_builder_t* arena;
  iree_string_builder_t* unescape_scratch;
} loom_serve_text_tool_param_builder_t;

static iree_status_t loom_serve_text_tool_append_unescaped(
    iree_string_view_t raw_key, iree_string_builder_t* scratch,
    iree_string_builder_t* arena, iree_host_size_t* out_offset,
    iree_host_size_t* out_length) {
  iree_string_view_t decoded = raw_key;
  if (iree_string_view_find_char(raw_key, '\\', 0) != IREE_STRING_VIEW_NPOS) {
    IREE_RETURN_IF_ERROR(iree_string_builder_reserve(scratch, raw_key.size));
    iree_host_size_t length = 0;
    IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw_key, scratch->capacity,
                                                   scratch->buffer, &length));
    decoded = iree_make_string_view(scratch->buffer, length);
  }
  *out_offset = arena->size;
  *out_length = decoded.size;
  return iree_string_builder_append_string(arena, decoded);
}

static iree_status_t loom_serve_text_tool_visit_property(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  (void)type;
  (void)value;
  loom_serve_text_tool_param_builder_t* builder = user_data;
  if (builder->tool_param_count >=
      LOOM_SERVE_TEXT_TOOL_CONSTRAINT_MAX_PARAM_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool parameters.properties exceeds %d entries",
                            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_MAX_PARAM_COUNT);
  }
  iree_host_size_t offset = 0;
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_tool_append_unescaped(
      key, builder->unescape_scratch, builder->arena, &offset, &length));
  if (!length) {
    return iree_ok_status();
  }
  const iree_host_size_t required = builder->param_count + 1;
  if (required > builder->param_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        builder->host_allocator, required, sizeof(*builder->params),
        &builder->param_capacity, (void**)&builder->params));
  }
  builder->params[builder->param_count++] = (loom_serve_text_tool_param_t){
      .offset = offset,
      .length = length,
  };
  ++builder->tool_param_count;
  return iree_ok_status();
}

typedef struct loom_serve_text_tool_properties_lookup_t {
  iree_string_view_t properties_object;
  bool found;
  iree_string_builder_t* scratch;
} loom_serve_text_tool_properties_lookup_t;

static iree_status_t loom_serve_text_tool_find_properties(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_tool_properties_lookup_t* lookup = user_data;
  if (iree_string_view_find_char(key, '\\', 0) != IREE_STRING_VIEW_NPOS) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_reserve(lookup->scratch, key.size));
    iree_host_size_t length = 0;
    IREE_RETURN_IF_ERROR(iree_json_unescape_string(
        key, lookup->scratch->capacity, lookup->scratch->buffer, &length));
    key = iree_make_string_view(lookup->scratch->buffer, length);
  }
  if (iree_string_view_equal(key, IREE_SV("properties"))) {
    if (type == IREE_JSON_VALUE_TYPE_OBJECT) {
      lookup->properties_object = value;
      lookup->found = true;
    }
    return iree_status_from_code(IREE_STATUS_CANCELLED);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_tool_copy_syntax(
    loom_serve_text_tool_syntax_t source, iree_allocator_t host_allocator,
    char** out_storage, loom_serve_text_tool_syntax_t* out_syntax) {
  const iree_string_view_t parts[7] = {
      source.call_open,
      source.name_to_key,
      source.name_to_close,
      source.key_to_value,
      source.value_close,
      source.after_value_to_key,
      source.after_value_to_close,
  };
  iree_host_size_t total = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(parts); ++i) {
    if (!parts[i].size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "tool constraint syntax delimiters must be "
                              "nonempty");
    }
    total += parts[i].size;
  }
  char* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total, (void**)&storage));
  iree_host_size_t cursor = 0;
  iree_string_view_t copied[7];
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(parts); ++i) {
    memcpy(storage + cursor, parts[i].data, parts[i].size);
    copied[i] = iree_make_string_view(storage + cursor, parts[i].size);
    cursor += parts[i].size;
  }
  *out_storage = storage;
  *out_syntax = (loom_serve_text_tool_syntax_t){
      .call_open = copied[0],
      .name_to_key = copied[1],
      .name_to_close = copied[2],
      .key_to_value = copied[3],
      .value_close = copied[4],
      .after_value_to_key = copied[5],
      .after_value_to_close = copied[6],
  };
  return iree_ok_status();
}

iree_status_t loom_serve_text_tool_constraint_create(
    const loom_serve_text_tool_vocab_t* vocab,
    loom_serve_text_tool_syntax_t syntax, iree_string_view_t tools_json,
    iree_allocator_t host_allocator,
    loom_serve_text_tool_constraint_t** out_constraint) {
  *out_constraint = NULL;
  if (!vocab) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tool constraint vocab must not be null");
  }
  loom_serve_text_tool_constraint_t* constraint = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*constraint), (void**)&constraint));
  memset(constraint, 0, sizeof(*constraint));
  constraint->host_allocator = host_allocator;
  constraint->vocab = vocab;
  constraint->call_open_stop = -1;
  constraint->value_close_stop = -1;
  constraint->value_close_prefix_stop = -1;
  constraint->value_close_end_stop = -1;
  constraint->value_close_bridge_stop = -1;
  constraint->call_close_stop = -1;
  iree_string_builder_initialize(host_allocator, &constraint->buffer);

  iree_status_t status = loom_serve_text_tool_copy_syntax(
      syntax, host_allocator, &constraint->syntax_storage, &constraint->syntax);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_tool_constraint_free(constraint);
    return status;
  }

  constraint->call_open_stop = loom_serve_text_tool_vocab_find_exact(
      vocab, constraint->syntax.call_open);
  constraint->value_close_stop = loom_serve_text_tool_vocab_find_exact(
      vocab, constraint->syntax.value_close);
  constraint->call_close_stop = loom_serve_text_tool_vocab_find_exact(
      vocab, constraint->syntax.after_value_to_close);
  if (constraint->value_close_stop < 0 &&
      constraint->syntax.value_close.size >= 2) {
    // When value_close is multi-token (e.g. "</arg_value>" -> "</", "arg",
    // "_value", ">"), also register its closing/bridging token pieces as
    // verification stops so speculative decoding halts before crossing into
    // AFTER_ARG_VALUE / ARG_KEY without a token mask.
    const iree_string_view_t vc = constraint->syntax.value_close;
    const iree_string_view_t close_end =
        iree_string_view_substr(vc, vc.size - 1, 1);
    constraint->value_close_end_stop =
        loom_serve_text_tool_vocab_find_exact(vocab, close_end);
    constraint->value_close_prefix_stop =
        loom_serve_text_tool_vocab_find_exact(vocab, IREE_SV("</"));
    if (constraint->value_close_prefix_stop < 0) {
      constraint->value_close_prefix_stop =
          loom_serve_text_tool_vocab_find_exact(
              vocab, iree_string_view_substr(vc, 0, 2));
    }
    if (constraint->syntax.after_value_to_key.size >= 1) {
      char bridge[2] = {vc.data[vc.size - 1],
                        constraint->syntax.after_value_to_key.data[0]};
      constraint->value_close_bridge_stop =
          loom_serve_text_tool_vocab_find_exact(
              vocab, iree_make_string_view(bridge, sizeof(bridge)));
    }
  }

  if (!tools_json.size) {
    *out_constraint = constraint;
    return iree_ok_status();
  }

  loom_serve_text_tool_schemas_t schemas;
  status = loom_serve_text_tool_schemas_initialize(tools_json, host_allocator,
                                                   &schemas);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_tool_constraint_free(constraint);
    return status;
  }

  iree_string_builder_t arena;
  iree_string_builder_initialize(host_allocator, &arena);
  iree_string_builder_t scratch;
  iree_string_builder_initialize(host_allocator, &scratch);
  loom_serve_text_tool_param_builder_t param_builder = {
      .host_allocator = host_allocator,
      .arena = &arena,
      .unescape_scratch = &scratch,
  };

  if (schemas.count) {
    status = iree_allocator_malloc_array(host_allocator, schemas.count,
                                         sizeof(*constraint->tools),
                                         (void**)&constraint->tools);
  }
  for (iree_host_size_t i = 0; i < schemas.count && iree_status_is_ok(status);
       ++i) {
    const loom_serve_text_chat_tool_t* tool = &schemas.values[i];
    if (!tool->name.size) {
      continue;
    }
    const iree_host_size_t name_offset = arena.size;
    status = iree_string_builder_append_string(&arena, tool->name);
    if (!iree_status_is_ok(status)) {
      break;
    }
    const iree_host_size_t param_begin = param_builder.param_count;
    param_builder.tool_param_count = 0;
    bool has_properties = false;
    if (tool->parameters.size) {
      loom_serve_text_tool_properties_lookup_t lookup = {.scratch = &scratch};
      iree_status_t lookup_status = iree_json_enumerate_object_typed(
          tool->parameters, loom_serve_text_tool_find_properties, &lookup);
      if (iree_status_is_cancelled(lookup_status)) {
        iree_status_free(lookup_status);
      } else {
        status = lookup_status;
      }
      if (iree_status_is_ok(status) && lookup.found) {
        has_properties = true;
        status = iree_json_enumerate_object_typed(
            lookup.properties_object, loom_serve_text_tool_visit_property,
            &param_builder);
      }
    }
    if (iree_status_is_ok(status)) {
      constraint->tools[constraint->tool_count++] =
          (loom_serve_text_tool_entry_t){
              .name_offset = name_offset,
              .name_length = tool->name.size,
              .param_begin = param_begin,
              .param_count = param_builder.tool_param_count,
              .has_properties = has_properties,
          };
    }
  }

  loom_serve_text_tool_schemas_deinitialize(&schemas);
  iree_string_builder_deinitialize(&scratch);
  if (iree_status_is_ok(status)) {
    constraint->params = param_builder.params;
    constraint->param_count = param_builder.param_count;
    constraint->name_arena_size = arena.size;
    constraint->name_arena = iree_string_builder_take_storage(&arena);
    *out_constraint = constraint;
  } else {
    iree_allocator_free(host_allocator, param_builder.params);
    iree_string_builder_deinitialize(&arena);
    loom_serve_text_tool_constraint_free(constraint);
  }
  return status;
}

void loom_serve_text_tool_constraint_free(
    loom_serve_text_tool_constraint_t* constraint) {
  if (!constraint) {
    return;
  }
  iree_allocator_t allocator = constraint->host_allocator;
  iree_string_builder_deinitialize(&constraint->buffer);
  iree_allocator_free(allocator, constraint->syntax_storage);
  iree_allocator_free(allocator, constraint->tools);
  iree_allocator_free(allocator, constraint->params);
  iree_allocator_free(allocator, constraint->name_arena);
  iree_allocator_free(allocator, constraint);
}

void loom_serve_text_tool_constraint_reset(
    loom_serve_text_tool_constraint_t* constraint) {
  constraint->state = LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE;
  constraint->active_tool = 0;
  iree_string_builder_reset(&constraint->buffer);
}

loom_serve_text_tool_constraint_state_t loom_serve_text_tool_constraint_state(
    const loom_serve_text_tool_constraint_t* constraint) {
  return constraint->state;
}

bool loom_serve_text_tool_constraint_is_constrained(
    const loom_serve_text_tool_constraint_t* constraint) {
  if (!constraint->tool_count) {
    return false;
  }
  switch (constraint->state) {
    case LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME:
    case LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY:
    case LOOM_SERVE_TEXT_TOOL_CONSTRAINT_AFTER_ARG_VALUE:
      return true;
    case LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE:
    case LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE:
      return false;
  }
  return false;
}

static void loom_serve_text_tool_append_stop(
    loom_serve_text_verification_stops_t* stops, int32_t token_id) {
  if (token_id < 0 ||
      stops->count >= LOOM_SERVE_TEXT_VERIFICATION_STOP_CAPACITY) {
    return;
  }
  for (uint32_t i = 0; i < stops->count; ++i) {
    if (stops->token_ids[i] == token_id) {
      return;
    }
  }
  stops->token_ids[stops->count++] = token_id;
}

loom_serve_text_verification_stops_t
loom_serve_text_tool_constraint_verification_stops(
    const loom_serve_text_tool_constraint_t* constraint) {
  loom_serve_text_verification_stops_t stops = {0};
  if (!constraint->tool_count) {
    return stops;
  }
  if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE) {
    loom_serve_text_tool_append_stop(&stops, constraint->call_open_stop);
  } else if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE) {
    loom_serve_text_tool_append_stop(&stops, constraint->value_close_stop);
    loom_serve_text_tool_append_stop(&stops, constraint->call_close_stop);
    loom_serve_text_tool_append_stop(&stops,
                                     constraint->value_close_bridge_stop);
    loom_serve_text_tool_append_stop(&stops, constraint->value_close_end_stop);
    loom_serve_text_tool_append_stop(&stops,
                                     constraint->value_close_prefix_stop);
  }
  return stops;
}

static iree_string_view_t loom_serve_text_tool_name(
    const loom_serve_text_tool_constraint_t* constraint,
    iree_host_size_t index) {
  const loom_serve_text_tool_entry_t* tool = &constraint->tools[index];
  return iree_make_string_view(constraint->name_arena + tool->name_offset,
                               tool->name_length);
}

static iree_string_view_t loom_serve_text_tool_param_name(
    const loom_serve_text_tool_constraint_t* constraint,
    iree_host_size_t index) {
  const loom_serve_text_tool_param_t* param = &constraint->params[index];
  return iree_make_string_view(constraint->name_arena + param->offset,
                               param->length);
}

// Virtual concatenation (part_a || part_b) helpers avoiding heap allocation.
static uint8_t loom_serve_text_concat_byte(iree_string_view_t part_a,
                                           iree_string_view_t part_b,
                                           iree_host_size_t index) {
  return index < part_a.size ? (uint8_t)part_a.data[index]
                             : (uint8_t)part_b.data[index - part_a.size];
}

static bool loom_serve_text_concat_matches_at(iree_string_view_t part_a,
                                              iree_string_view_t part_b,
                                              iree_host_size_t offset,
                                              iree_string_view_t slice) {
  const iree_host_size_t total = part_a.size + part_b.size;
  if (offset > total || slice.size > total - offset) {
    return false;
  }
  if (offset < part_a.size) {
    const iree_host_size_t first = iree_min(slice.size, part_a.size - offset);
    if (first && memcmp(part_a.data + offset, slice.data, first) != 0) {
      return false;
    }
    const iree_host_size_t rest = slice.size - first;
    if (rest && memcmp(part_b.data, slice.data + first, rest) != 0) {
      return false;
    }
    return true;
  }
  const iree_host_size_t b_offset = offset - part_a.size;
  return !slice.size ||
         memcmp(part_b.data + b_offset, slice.data, slice.size) == 0;
}

static bool loom_serve_text_view_starts_with_concat(iree_string_view_t text,
                                                    iree_string_view_t part_a,
                                                    iree_string_view_t part_b) {
  const iree_host_size_t target_size = part_a.size + part_b.size;
  if (text.size < target_size) {
    return false;
  }
  if (part_a.size && memcmp(text.data, part_a.data, part_a.size) != 0) {
    return false;
  }
  if (part_b.size &&
      memcmp(text.data + part_a.size, part_b.data, part_b.size) != 0) {
    return false;
  }
  return true;
}

static iree_host_size_t loom_serve_text_find_substring(
    iree_string_view_t haystack, iree_string_view_t needle) {
  if (!needle.size || needle.size > haystack.size) {
    return IREE_STRING_VIEW_NPOS;
  }
  const iree_host_size_t last = haystack.size - needle.size;
  for (iree_host_size_t i = 0; i <= last; ++i) {
    if (haystack.data[i] == needle.data[0] &&
        memcmp(haystack.data + i, needle.data, needle.size) == 0) {
      return i;
    }
  }
  return IREE_STRING_VIEW_NPOS;
}

static iree_status_t loom_serve_text_keep_tail(iree_string_builder_t* buffer,
                                               iree_host_size_t max_tail) {
  if (buffer->size <= max_tail) {
    return iree_ok_status();
  }
  if (!max_tail) {
    iree_string_builder_reset(buffer);
    return iree_ok_status();
  }
  const iree_host_size_t drop = buffer->size - max_tail;
  memmove(buffer->buffer, buffer->buffer + drop, max_tail);
  buffer->size = max_tail;
  buffer->buffer[max_tail] = '\0';
  return iree_ok_status();
}

static bool loom_serve_text_tool_can_have_keys(
    const loom_serve_text_tool_entry_t* tool) {
  return tool->param_count > 0 || !tool->has_properties;
}

static iree_status_t loom_serve_text_tool_constraint_feed_bytes(
    loom_serve_text_tool_constraint_t* constraint, iree_string_view_t bytes) {
  if (!constraint->tool_count || !bytes.size) {
    return iree_ok_status();
  }
  iree_string_view_t remaining = bytes;
  while (remaining.size) {
    if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE) {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_string(&constraint->buffer, remaining));
      const iree_string_view_t view =
          iree_string_builder_view(&constraint->buffer);
      const iree_host_size_t pos =
          loom_serve_text_find_substring(view, constraint->syntax.call_open);
      if (pos != IREE_STRING_VIEW_NPOS) {
        const iree_host_size_t after = pos + constraint->syntax.call_open.size;
        const iree_host_size_t tail_len = view.size - after;
        remaining = iree_string_view_substr(
            remaining, remaining.size - tail_len, tail_len);
        iree_string_builder_reset(&constraint->buffer);
        constraint->state = LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME;
      } else {
        remaining = iree_string_view_empty();
        const iree_host_size_t keep = constraint->syntax.call_open.size - 1;
        IREE_RETURN_IF_ERROR(
            loom_serve_text_keep_tail(&constraint->buffer, keep));
      }
      continue;
    }

    if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE) {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_string(&constraint->buffer, remaining));
      const iree_string_view_t view =
          iree_string_builder_view(&constraint->buffer);
      const iree_host_size_t close_val_pos =
          loom_serve_text_find_substring(view, constraint->syntax.value_close);
      const iree_host_size_t close_call_pos = loom_serve_text_find_substring(
          view, constraint->syntax.after_value_to_close);
      if (close_val_pos != IREE_STRING_VIEW_NPOS &&
          (close_call_pos == IREE_STRING_VIEW_NPOS ||
           close_val_pos <= close_call_pos)) {
        const iree_host_size_t after =
            close_val_pos + constraint->syntax.value_close.size;
        const iree_host_size_t tail_len = view.size - after;
        remaining = iree_string_view_substr(
            remaining, remaining.size - tail_len, tail_len);
        iree_string_builder_reset(&constraint->buffer);
        constraint->state =
            constraint->tools[constraint->active_tool].has_properties
                ? LOOM_SERVE_TEXT_TOOL_CONSTRAINT_AFTER_ARG_VALUE
                : LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE;
      } else if (close_call_pos != IREE_STRING_VIEW_NPOS) {
        const iree_host_size_t after =
            close_call_pos + constraint->syntax.after_value_to_close.size;
        const iree_host_size_t tail_len = view.size - after;
        remaining = iree_string_view_substr(
            remaining, remaining.size - tail_len, tail_len);
        loom_serve_text_tool_constraint_reset(constraint);
      } else {
        remaining = iree_string_view_empty();
        const iree_host_size_t max_delim =
            iree_max(constraint->syntax.value_close.size,
                     constraint->syntax.after_value_to_close.size);
        IREE_RETURN_IF_ERROR(
            loom_serve_text_keep_tail(&constraint->buffer, max_delim - 1));
      }
      continue;
    }

    // Constrained states: TOOL_NAME, ARG_KEY, AFTER_ARG_VALUE.
    // A single BPE token may span a state boundary (e.g. ">true" closing
    // "<arg_value>" and starting the value, or ">name" closing "<arg_key>" and
    // starting a key). Transition on a full prefix match and carry any trailing
    // bytes forward in |remaining|.
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(&constraint->buffer, remaining));
    const iree_string_view_t buf =
        iree_string_builder_view(&constraint->buffer);

    if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME) {
      bool any_prefix = false;
      bool transitioned = false;
      for (iree_host_size_t i = 0; i < constraint->tool_count; ++i) {
        const iree_string_view_t name =
            loom_serve_text_tool_name(constraint, i);
        if (loom_serve_text_tool_can_have_keys(&constraint->tools[i])) {
          if (loom_serve_text_view_starts_with_concat(
                  buf, name, constraint->syntax.name_to_key)) {
            const iree_host_size_t consumed =
                name.size + constraint->syntax.name_to_key.size;
            const iree_host_size_t tail_len = buf.size - consumed;
            remaining = iree_string_view_substr(
                remaining, remaining.size - tail_len, tail_len);
            constraint->active_tool = i;
            iree_string_builder_reset(&constraint->buffer);
            constraint->state = constraint->tools[i].has_properties
                                    ? LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY
                                    : LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE;
            transitioned = true;
            break;
          }
          if (loom_serve_text_concat_matches_at(
                  name, constraint->syntax.name_to_key, 0, buf)) {
            any_prefix = true;
          }
        }
        if (loom_serve_text_view_starts_with_concat(
                buf, name, constraint->syntax.name_to_close)) {
          const iree_host_size_t consumed =
              name.size + constraint->syntax.name_to_close.size;
          const iree_host_size_t tail_len = buf.size - consumed;
          remaining = iree_string_view_substr(
              remaining, remaining.size - tail_len, tail_len);
          loom_serve_text_tool_constraint_reset(constraint);
          transitioned = true;
          break;
        }
        if (loom_serve_text_concat_matches_at(
                name, constraint->syntax.name_to_close, 0, buf)) {
          any_prefix = true;
        }
      }
      if (!transitioned) {
        remaining = iree_string_view_empty();
        if (!any_prefix) {
          loom_serve_text_tool_constraint_reset(constraint);
        }
      }
      continue;
    }

    if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY) {
      const loom_serve_text_tool_entry_t* tool =
          &constraint->tools[constraint->active_tool];
      bool any_prefix = false;
      bool transitioned = false;
      for (iree_host_size_t i = 0; i < tool->param_count; ++i) {
        const iree_string_view_t param =
            loom_serve_text_tool_param_name(constraint, tool->param_begin + i);
        if (loom_serve_text_view_starts_with_concat(
                buf, param, constraint->syntax.key_to_value)) {
          const iree_host_size_t consumed =
              param.size + constraint->syntax.key_to_value.size;
          const iree_host_size_t tail_len = buf.size - consumed;
          remaining = iree_string_view_substr(
              remaining, remaining.size - tail_len, tail_len);
          iree_string_builder_reset(&constraint->buffer);
          constraint->state = LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE;
          transitioned = true;
          break;
        }
        if (loom_serve_text_concat_matches_at(
                param, constraint->syntax.key_to_value, 0, buf)) {
          any_prefix = true;
        }
      }
      if (!transitioned) {
        remaining = iree_string_view_empty();
        if (!any_prefix) {
          loom_serve_text_tool_constraint_reset(constraint);
        }
      }
      continue;
    }

    if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_AFTER_ARG_VALUE) {
      const loom_serve_text_tool_entry_t* tool =
          &constraint->tools[constraint->active_tool];
      bool any_prefix = false;
      bool transitioned = false;
      if (loom_serve_text_tool_can_have_keys(tool)) {
        if (loom_serve_text_view_starts_with_concat(
                buf, constraint->syntax.after_value_to_key,
                iree_string_view_empty())) {
          const iree_host_size_t consumed =
              constraint->syntax.after_value_to_key.size;
          const iree_host_size_t tail_len = buf.size - consumed;
          remaining = iree_string_view_substr(
              remaining, remaining.size - tail_len, tail_len);
          iree_string_builder_reset(&constraint->buffer);
          constraint->state = tool->has_properties
                                  ? LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY
                                  : LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE;
          transitioned = true;
        } else if (loom_serve_text_concat_matches_at(
                       constraint->syntax.after_value_to_key,
                       iree_string_view_empty(), 0, buf)) {
          any_prefix = true;
        }
      }
      if (!transitioned) {
        if (loom_serve_text_view_starts_with_concat(
                buf, constraint->syntax.after_value_to_close,
                iree_string_view_empty())) {
          const iree_host_size_t consumed =
              constraint->syntax.after_value_to_close.size;
          const iree_host_size_t tail_len = buf.size - consumed;
          remaining = iree_string_view_substr(
              remaining, remaining.size - tail_len, tail_len);
          loom_serve_text_tool_constraint_reset(constraint);
          transitioned = true;
        } else if (loom_serve_text_concat_matches_at(
                       constraint->syntax.after_value_to_close,
                       iree_string_view_empty(), 0, buf)) {
          any_prefix = true;
        }
      }
      if (!transitioned) {
        remaining = iree_string_view_empty();
        if (!any_prefix) {
          loom_serve_text_tool_constraint_reset(constraint);
        }
      }
      continue;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_tool_constraint_consume(
    loom_serve_text_tool_constraint_t* constraint, iree_host_size_t count,
    const int32_t* token_ids) {
  if (!constraint->tool_count || !count) {
    return iree_ok_status();
  }
  if (!token_ids) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "token_ids must not be null");
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    const int32_t token_id = token_ids[i];
    if (token_id == constraint->vocab->eos_token) {
      loom_serve_text_tool_constraint_reset(constraint);
      continue;
    }
    const iree_string_view_t piece =
        loom_serve_text_tool_vocab_piece(constraint->vocab, token_id);
    IREE_RETURN_IF_ERROR(
        loom_serve_text_tool_constraint_feed_bytes(constraint, piece));
  }
  return iree_ok_status();
}

// Simulates whether appending |piece| from |(state, active_tool, buf)| stays
// valid across one or more FSM state boundaries (supporting BPE tokens such as
// ">true" or ">name" that close a tag and begin the next state in one token).
static bool loom_serve_text_tool_piece_valid(
    const loom_serve_text_tool_constraint_t* constraint,
    loom_serve_text_tool_constraint_state_t state, iree_host_size_t active_tool,
    iree_string_view_t buf, iree_string_view_t piece) {
  while (piece.size) {
    if (state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE) {
      const iree_host_size_t pos =
          loom_serve_text_find_substring(piece, constraint->syntax.call_open);
      if (pos == IREE_STRING_VIEW_NPOS) {
        return true;
      }
      piece = iree_string_view_remove_prefix(
          piece, pos + constraint->syntax.call_open.size);
      buf = iree_string_view_empty();
      state = LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME;
      continue;
    }

    if (state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE) {
      const iree_host_size_t close_val_pos =
          loom_serve_text_find_substring(piece, constraint->syntax.value_close);
      const iree_host_size_t close_call_pos = loom_serve_text_find_substring(
          piece, constraint->syntax.after_value_to_close);
      if (close_val_pos != IREE_STRING_VIEW_NPOS &&
          (close_call_pos == IREE_STRING_VIEW_NPOS ||
           close_val_pos <= close_call_pos)) {
        piece = iree_string_view_remove_prefix(
            piece, close_val_pos + constraint->syntax.value_close.size);
        buf = iree_string_view_empty();
        state = constraint->tools[active_tool].has_properties
                    ? LOOM_SERVE_TEXT_TOOL_CONSTRAINT_AFTER_ARG_VALUE
                    : LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE;
        continue;
      }
      if (close_call_pos != IREE_STRING_VIEW_NPOS) {
        piece = iree_string_view_remove_prefix(
            piece,
            close_call_pos + constraint->syntax.after_value_to_close.size);
        buf = iree_string_view_empty();
        state = LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE;
        continue;
      }
      return true;
    }

    bool transitioned = false;
    if (state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME) {
      for (iree_host_size_t i = 0; i < constraint->tool_count; ++i) {
        const iree_string_view_t name =
            loom_serve_text_tool_name(constraint, i);
        if (loom_serve_text_tool_can_have_keys(&constraint->tools[i])) {
          const iree_host_size_t target_len =
              name.size + constraint->syntax.name_to_key.size;
          if (buf.size < target_len &&
              loom_serve_text_concat_matches_at(
                  name, constraint->syntax.name_to_key, 0, buf)) {
            const iree_host_size_t rem = target_len - buf.size;
            if (piece.size <= rem) {
              if (loom_serve_text_concat_matches_at(
                      name, constraint->syntax.name_to_key, buf.size, piece)) {
                return true;
              }
            } else if (loom_serve_text_concat_matches_at(
                           name, constraint->syntax.name_to_key, buf.size,
                           iree_string_view_substr(piece, 0, rem))) {
              if (loom_serve_text_tool_piece_valid(
                      constraint,
                      constraint->tools[i].has_properties
                          ? LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY
                          : LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE,
                      i, iree_string_view_empty(),
                      iree_string_view_remove_prefix(piece, rem))) {
                return true;
              }
            }
          }
        }
        const iree_host_size_t close_len =
            name.size + constraint->syntax.name_to_close.size;
        if (buf.size < close_len &&
            loom_serve_text_concat_matches_at(
                name, constraint->syntax.name_to_close, 0, buf)) {
          const iree_host_size_t rem = close_len - buf.size;
          if (piece.size <= rem) {
            if (loom_serve_text_concat_matches_at(
                    name, constraint->syntax.name_to_close, buf.size, piece)) {
              return true;
            }
          } else if (loom_serve_text_concat_matches_at(
                         name, constraint->syntax.name_to_close, buf.size,
                         iree_string_view_substr(piece, 0, rem))) {
            piece = iree_string_view_remove_prefix(piece, rem);
            buf = iree_string_view_empty();
            state = LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE;
            transitioned = true;
            break;
          }
        }
      }
      if (!transitioned) {
        return false;
      }
      continue;
    }

    if (state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY) {
      const loom_serve_text_tool_entry_t* tool =
          &constraint->tools[active_tool];
      for (iree_host_size_t i = 0; i < tool->param_count; ++i) {
        const iree_string_view_t param =
            loom_serve_text_tool_param_name(constraint, tool->param_begin + i);
        const iree_host_size_t target_len =
            param.size + constraint->syntax.key_to_value.size;
        if (buf.size < target_len &&
            loom_serve_text_concat_matches_at(
                param, constraint->syntax.key_to_value, 0, buf)) {
          const iree_host_size_t rem = target_len - buf.size;
          if (piece.size <= rem) {
            if (loom_serve_text_concat_matches_at(
                    param, constraint->syntax.key_to_value, buf.size, piece)) {
              return true;
            }
          } else if (loom_serve_text_concat_matches_at(
                         param, constraint->syntax.key_to_value, buf.size,
                         iree_string_view_substr(piece, 0, rem))) {
            piece = iree_string_view_remove_prefix(piece, rem);
            buf = iree_string_view_empty();
            state = LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE;
            transitioned = true;
            break;
          }
        }
      }
      if (!transitioned) {
        return false;
      }
      continue;
    }

    if (state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_AFTER_ARG_VALUE) {
      const loom_serve_text_tool_entry_t* tool =
          &constraint->tools[active_tool];
      if (loom_serve_text_tool_can_have_keys(tool) &&
          buf.size < constraint->syntax.after_value_to_key.size &&
          loom_serve_text_concat_matches_at(
              constraint->syntax.after_value_to_key, iree_string_view_empty(),
              0, buf)) {
        const iree_host_size_t rem =
            constraint->syntax.after_value_to_key.size - buf.size;
        if (piece.size <= rem) {
          if (loom_serve_text_concat_matches_at(
                  constraint->syntax.after_value_to_key,
                  iree_string_view_empty(), buf.size, piece)) {
            return true;
          }
        } else if (loom_serve_text_concat_matches_at(
                       constraint->syntax.after_value_to_key,
                       iree_string_view_empty(), buf.size,
                       iree_string_view_substr(piece, 0, rem))) {
          piece = iree_string_view_remove_prefix(piece, rem);
          buf = iree_string_view_empty();
          state = tool->has_properties
                      ? LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY
                      : LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE;
          continue;
        }
      }
      if (buf.size < constraint->syntax.after_value_to_close.size &&
          loom_serve_text_concat_matches_at(
              constraint->syntax.after_value_to_close, iree_string_view_empty(),
              0, buf)) {
        const iree_host_size_t rem =
            constraint->syntax.after_value_to_close.size - buf.size;
        if (piece.size <= rem) {
          if (loom_serve_text_concat_matches_at(
                  constraint->syntax.after_value_to_close,
                  iree_string_view_empty(), buf.size, piece)) {
            return true;
          }
        } else if (loom_serve_text_concat_matches_at(
                       constraint->syntax.after_value_to_close,
                       iree_string_view_empty(), buf.size,
                       iree_string_view_substr(piece, 0, rem))) {
          piece = iree_string_view_remove_prefix(piece, rem);
          buf = iree_string_view_empty();
          state = LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE;
          continue;
        }
      }
      return false;
    }
    return false;
  }
  return true;
}

static bool loom_serve_text_tool_collect_first_bytes(
    const loom_serve_text_tool_constraint_t* constraint,
    iree_string_view_t prefix, uint64_t first_byte_mask[4]) {
  memset(first_byte_mask, 0, 4 * sizeof(uint64_t));
  bool found = false;
  if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME) {
    for (iree_host_size_t i = 0; i < constraint->tool_count; ++i) {
      const iree_string_view_t name = loom_serve_text_tool_name(constraint, i);
      if (loom_serve_text_tool_can_have_keys(&constraint->tools[i])) {
        const iree_host_size_t total =
            name.size + constraint->syntax.name_to_key.size;
        if (prefix.size < total &&
            loom_serve_text_concat_matches_at(
                name, constraint->syntax.name_to_key, 0, prefix)) {
          const uint8_t b = loom_serve_text_concat_byte(
              name, constraint->syntax.name_to_key, prefix.size);
          first_byte_mask[b >> 6] |= 1ull << (b & 63);
          found = true;
        }
      }
      const iree_host_size_t close_total =
          name.size + constraint->syntax.name_to_close.size;
      if (prefix.size < close_total &&
          loom_serve_text_concat_matches_at(
              name, constraint->syntax.name_to_close, 0, prefix)) {
        const uint8_t b = loom_serve_text_concat_byte(
            name, constraint->syntax.name_to_close, prefix.size);
        first_byte_mask[b >> 6] |= 1ull << (b & 63);
        found = true;
      }
    }
  } else if (constraint->state == LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY) {
    const loom_serve_text_tool_entry_t* tool =
        &constraint->tools[constraint->active_tool];
    for (iree_host_size_t i = 0; i < tool->param_count; ++i) {
      const iree_string_view_t param =
          loom_serve_text_tool_param_name(constraint, tool->param_begin + i);
      const iree_host_size_t total =
          param.size + constraint->syntax.key_to_value.size;
      if (prefix.size < total &&
          loom_serve_text_concat_matches_at(
              param, constraint->syntax.key_to_value, 0, prefix)) {
        const uint8_t b = loom_serve_text_concat_byte(
            param, constraint->syntax.key_to_value, prefix.size);
        first_byte_mask[b >> 6] |= 1ull << (b & 63);
        found = true;
      }
    }
  } else if (constraint->state ==
             LOOM_SERVE_TEXT_TOOL_CONSTRAINT_AFTER_ARG_VALUE) {
    const loom_serve_text_tool_entry_t* tool =
        &constraint->tools[constraint->active_tool];
    if (loom_serve_text_tool_can_have_keys(tool) &&
        prefix.size < constraint->syntax.after_value_to_key.size &&
        loom_serve_text_concat_matches_at(constraint->syntax.after_value_to_key,
                                          iree_string_view_empty(), 0,
                                          prefix)) {
      const uint8_t b =
          (uint8_t)constraint->syntax.after_value_to_key.data[prefix.size];
      first_byte_mask[b >> 6] |= 1ull << (b & 63);
      found = true;
    }
    if (prefix.size < constraint->syntax.after_value_to_close.size &&
        loom_serve_text_concat_matches_at(
            constraint->syntax.after_value_to_close, iree_string_view_empty(),
            0, prefix)) {
      const uint8_t b =
          (uint8_t)constraint->syntax.after_value_to_close.data[prefix.size];
      first_byte_mask[b >> 6] |= 1ull << (b & 63);
      found = true;
    }
  }
  return found;
}

iree_status_t loom_serve_text_tool_constraint_fill_mask(
    loom_serve_text_tool_constraint_t* constraint, uint32_t* mask_words,
    iree_host_size_t mask_word_capacity, loom_serve_text_token_mask_t* out_mask,
    bool* out_constrained) {
  *out_mask = (loom_serve_text_token_mask_t){0};
  *out_constrained = false;
  if (!loom_serve_text_tool_constraint_is_constrained(constraint)) {
    return iree_ok_status();
  }
  const loom_serve_text_tool_vocab_t* vocab = constraint->vocab;
  if (!mask_words || mask_word_capacity < vocab->mask_words) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "token mask storage requires at least %zu words, got %zu",
        vocab->mask_words, mask_word_capacity);
  }

  const iree_string_view_t prefix =
      iree_string_builder_view(&constraint->buffer);
  uint64_t first_byte_mask[4];
  const bool has_targets = loom_serve_text_tool_collect_first_bytes(
      constraint, prefix, first_byte_mask);

  memset(mask_words, 0, vocab->mask_words * sizeof(uint32_t));
  iree_host_size_t allowed_count = 0;
  if (has_targets) {
    for (iree_host_size_t id = 0; id < vocab->capacity; ++id) {
      if ((int32_t)id == vocab->eos_token) {
        continue;
      }
      const loom_serve_text_tool_vocab_entry_t entry = vocab->entries[id];
      if (!iree_any_bit_set(entry.flags, TOOL_VOCAB_ENTRY_VALID) ||
          !entry.length) {
        continue;
      }
      const char* data = vocab->text_data + entry.offset;
      const uint8_t b0 = (uint8_t)data[0];
      if (!(first_byte_mask[b0 >> 6] & (1ull << (b0 & 63)))) {
        continue;
      }
      const iree_string_view_t piece =
          iree_make_string_view(data, entry.length);
      if (loom_serve_text_tool_piece_valid(constraint, constraint->state,
                                           constraint->active_tool, prefix,
                                           piece)) {
        mask_words[id >> 5] |= 1u << (id & 31);
        ++allowed_count;
      }
    }
  }

  if (!allowed_count) {
    // Never emit an all-zero mask; release cleanly to unconstrained mode.
    loom_serve_text_tool_constraint_reset(constraint);
    return iree_ok_status();
  }
  *out_mask = (loom_serve_text_token_mask_t){
      .words = mask_words,
      .word_count = vocab->mask_words,
  };
  *out_constrained = true;
  return iree_ok_status();
}
