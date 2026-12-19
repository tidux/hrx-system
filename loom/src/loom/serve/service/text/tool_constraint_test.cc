// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/tool_constraint.h"

#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/vocab/vocab.h"

namespace {

bool IsAllowed(const loom_serve_text_token_mask_t& mask, int32_t token_id) {
  if (!mask.words) {
    return true;
  }
  const size_t word = static_cast<size_t>(token_id) >> 5;
  if (word >= mask.word_count) {
    return false;
  }
  return (mask.words[word] & (1u << (static_cast<uint32_t>(token_id) & 31u))) !=
         0;
}

int32_t LookupId(const iree_tokenizer_t* tokenizer, const char* text) {
  const int32_t id = iree_tokenizer_vocab_lookup(
      iree_tokenizer_vocab(tokenizer), iree_make_cstring_view(text));
  EXPECT_GE(id, 0) << "missing token: " << text;
  return id;
}

const char* kGlmTokenizerJson = R"({
  "added_tokens": [
    {"id": 0, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 4, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "decoder": {"type": "ByteFallback"},
  "model": {
    "type": "BPE",
    "vocab": {
      "<|im_end|>": 0,
      "<tool_call>": 1,
      "</tool_call>": 2,
      "<think>": 3,
      "</think>": 4,
      "hello": 5,
      " ": 6,
      "<": 7,
      "</": 8,
      ">": 9,
      "/": 31,
      "arg": 10,
      "_key": 11,
      "_value": 12,
      "shell": 13,
      "sh": 14,
      "ell": 15,
      "file_read": 16,
      "ping": 17,
      "unknown_tool": 18,
      "command": 19,
      "com": 20,
      "mand": 21,
      "c": 22,
      "ommand": 23,
      "cmd": 24,
      "md": 25,
      "approved": 26,
      "path": 27,
      "true": 28,
      "ls -la": 29,
      "open_tool": 30,
      "><": 32,
      ">true": 33,
      ">command": 34,
      ">cmd": 35
    },
    "merges": []
  }
})";

const char* kToolsJson = R"([
  {
    "type": "function",
    "function": {
      "name": "shell",
      "parameters": {
        "type": "object",
        "properties": {
          "approved": {"type": "boolean"},
          "command": {"type": "string"}
        },
        "required": ["command"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "file_read",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {"type": "string"}
        },
        "required": ["path"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "ping",
      "parameters": {
        "type": "object",
        "properties": {}
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "open_tool"
    }
  }
])";

class ToolConstraintTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(kGlmTokenizerJson), iree_allocator_system(),
        &tokenizer_));
    eos_id_ = LookupId(tokenizer_, "<|im_end|>");
    IREE_ASSERT_OK(loom_serve_text_tool_vocab_create(
        tokenizer_, eos_id_, iree_allocator_system(), &vocab_));
    mask_storage_.resize(loom_serve_text_tool_vocab_mask_words(vocab_));
  }

  void TearDown() override {
    loom_serve_text_tool_vocab_free(vocab_);
    iree_tokenizer_free(tokenizer_);
  }

  int32_t Id(const char* text) const { return LookupId(tokenizer_, text); }

  iree_tokenizer_t* tokenizer_ = nullptr;
  loom_serve_text_tool_vocab_t* vocab_ = nullptr;
  int32_t eos_id_ = -1;
  std::vector<uint32_t> mask_storage_;
};

TEST_F(ToolConstraintTest, LagunaGlmBlocksUndeclaredCmdParameter) {
  loom_serve_text_tool_constraint_t* constraint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_create(
      vocab_, loom_serve_text_tool_syntax_glm(),
      iree_make_cstring_view(kToolsJson), iree_allocator_system(),
      &constraint));

  // Unconstrained during reasoning/prose; verification stop watches
  // <tool_call>.
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE);
  EXPECT_FALSE(loom_serve_text_tool_constraint_is_constrained(constraint));
  const auto idle_stops =
      loom_serve_text_tool_constraint_verification_stops(constraint);
  ASSERT_EQ(idle_stops.count, 1u);
  EXPECT_EQ(idle_stops.token_ids[0], Id("<tool_call>"));

  const int32_t prose[] = {Id("<think>"), Id("hello"), Id("</think>"),
                           Id("<tool_call>")};
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_consume(constraint, 4, prose));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME);
  EXPECT_TRUE(loom_serve_text_tool_constraint_is_constrained(constraint));
  EXPECT_EQ(
      loom_serve_text_tool_constraint_verification_stops(constraint).count, 0u);

  loom_serve_text_token_mask_t mask = {nullptr, 0};
  bool constrained = false;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id("shell")));
  EXPECT_TRUE(IsAllowed(mask, Id("sh")));
  EXPECT_TRUE(IsAllowed(mask, Id("file_read")));
  EXPECT_TRUE(IsAllowed(mask, Id("ping")));
  EXPECT_FALSE(IsAllowed(mask, Id("unknown_tool")));
  EXPECT_FALSE(IsAllowed(mask, Id("cmd")));
  EXPECT_FALSE(IsAllowed(mask, eos_id_));

  // Multi-token tool name ("sh" + "ell") and multi-token "<arg_key>".
  const int32_t sh = Id("sh");
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_consume(constraint, 1, &sh));
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id("ell")));
  EXPECT_FALSE(IsAllowed(mask, Id("shell")));
  EXPECT_FALSE(IsAllowed(mask, Id("file_read")));

  const int32_t finish_name_and_open_key[] = {Id("ell"), Id("<"), Id("arg"),
                                              Id("_key"), Id(">")};
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_consume(
      constraint, 5, finish_name_and_open_key));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY);

  // Inside shell's <arg_key>: "command" and "approved" are allowed; "cmd" and
  // file_read's "path" are masked out.
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id("command")));
  EXPECT_TRUE(IsAllowed(mask, Id("com")));
  EXPECT_TRUE(IsAllowed(mask, Id("c")));
  EXPECT_TRUE(IsAllowed(mask, Id("approved")));
  EXPECT_FALSE(IsAllowed(mask, Id("cmd")));
  EXPECT_FALSE(IsAllowed(mask, Id("path")));
  EXPECT_FALSE(IsAllowed(mask, eos_id_));

  // Even after emitting "c", "md" is masked out while "ommand" is allowed.
  const int32_t c_tok = Id("c");
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 1, &c_tok));
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id("ommand")));
  EXPECT_FALSE(IsAllowed(mask, Id("md")));
  EXPECT_FALSE(IsAllowed(mask, Id("approved")));

  const int32_t finish_key[] = {Id("ommand"), Id("</"),     Id("arg"),
                                Id("_key"),   Id(">"),      Id("<"),
                                Id("arg"),    Id("_value"), Id(">")};
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 9, finish_key));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE);
  EXPECT_FALSE(loom_serve_text_tool_constraint_is_constrained(constraint));
  const auto val_stops =
      loom_serve_text_tool_constraint_verification_stops(constraint);
  ASSERT_EQ(val_stops.count, 4u);
  EXPECT_EQ(val_stops.token_ids[0], Id("</tool_call>"));
  EXPECT_EQ(val_stops.token_ids[1], Id("><"));
  EXPECT_EQ(val_stops.token_ids[2], Id(">"));
  EXPECT_EQ(val_stops.token_ids[3], Id("</"));

  // Argument value is unconstrained until </arg_value>.
  const int32_t val_and_close[] = {Id("ls -la"), Id("</"), Id("arg"),
                                   Id("_value"), Id(">")};
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 5, val_and_close));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_AFTER_ARG_VALUE);

  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id("<")));
  EXPECT_TRUE(IsAllowed(mask, Id("</tool_call>")));
  EXPECT_FALSE(IsAllowed(mask, Id("hello")));
  EXPECT_FALSE(IsAllowed(mask, Id("cmd")));

  // Second parameter ("approved") and close tool call.
  const int32_t second_param[] = {
      Id("<"),        Id("arg"),  Id("_key"),         Id(">"),
      Id("approved"), Id("</"),   Id("arg"),          Id("_key"),
      Id(">"),        Id("<"),    Id("arg"),          Id("_value"),
      Id(">"),        Id("true"), Id("</"),           Id("arg"),
      Id("_value"),   Id(">"),    Id("</tool_call>"),
  };
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 19, second_param));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE);

  // Parallel second tool call switches parameter schema to file_read ("path").
  const int32_t second_call[] = {Id("<tool_call>"), Id("file_read"), Id("<"),
                                 Id("arg"),         Id("_key"),      Id(">")};
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 6, second_call));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY);
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id("path")));
  EXPECT_FALSE(IsAllowed(mask, Id("command")));
  EXPECT_FALSE(IsAllowed(mask, Id("cmd")));

  loom_serve_text_tool_constraint_free(constraint);
}

TEST_F(ToolConstraintTest, AllowsCrossBoundaryBpeTokensAndBlocksInvalidKey) {
  loom_serve_text_tool_constraint_t* constraint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_create(
      vocab_, loom_serve_text_tool_syntax_glm(),
      iree_make_cstring_view(kToolsJson), iree_allocator_system(),
      &constraint));

  // TOOL_NAME -> ARG_KEY via merged ">command" token while blocking ">cmd".
  const int32_t open_name[] = {Id("<tool_call>"), Id("shell"), Id("<"),
                               Id("arg"), Id("_key")};
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 5, open_name));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME);

  loom_serve_text_token_mask_t mask = {0};
  bool constrained = false;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id(">")));
  EXPECT_TRUE(IsAllowed(mask, Id(">command")));
  EXPECT_FALSE(IsAllowed(mask, Id(">cmd")));
  EXPECT_FALSE(IsAllowed(mask, Id(">true")));

  // Consuming ">command" crosses TOOL_NAME -> ARG_KEY with buffer "command".
  const int32_t cross_to_key = Id(">command");
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 1, &cross_to_key));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY);

  // Finish command value, bridge with "><", then test ">true" closing
  // "<arg_value" on the "approved" parameter.
  const int32_t to_approved_val[] = {
      Id("</"),       Id("arg"),    Id("_key"),   Id("><"),   Id("arg"),
      Id("_value"),   Id(">"),      Id("ls -la"), Id("</"),   Id("arg"),
      Id("_value"),   Id("><"),     Id("arg"),    Id("_key"), Id(">"),
      Id("approved"), Id("</"),     Id("arg"),    Id("_key"), Id("><"),
      Id("arg"),      Id("_value"),
  };
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_consume(
      constraint, IREE_ARRAYSIZE(to_approved_val), to_approved_val));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY);

  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id(">")));
  EXPECT_TRUE(IsAllowed(mask, Id(">true")));

  // Consuming ">true" crosses ARG_KEY -> ARG_VALUE cleanly.
  const int32_t cross_to_val = Id(">true");
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 1, &cross_to_val));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE);

  const int32_t close_call[] = {Id("</"), Id("arg"), Id("_value"), Id(">"),
                                Id("</tool_call>")};
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 5, close_call));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE);

  loom_serve_text_tool_constraint_free(constraint);
}

TEST_F(ToolConstraintTest, ZeroArgumentToolForbidsParameterKeys) {
  loom_serve_text_tool_constraint_t* constraint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_create(
      vocab_, loom_serve_text_tool_syntax_glm(),
      iree_make_cstring_view(kToolsJson), iree_allocator_system(),
      &constraint));

  const int32_t open_ping[] = {Id("<tool_call>"), Id("ping")};
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 2, open_ping));
  loom_serve_text_token_mask_t mask = {nullptr, 0};
  bool constrained = false;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id("</tool_call>")));
  EXPECT_TRUE(IsAllowed(mask, Id("</")));
  // '<' is also a prefix of "</tool_call>", but once '<' is emitted, "arg" is
  // forbidden because zero-argument ping only allows "</tool_call>".
  const int32_t lt = Id("<");
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_consume(constraint, 1, &lt));
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, Id("/")));
  EXPECT_FALSE(IsAllowed(mask, Id("arg")));

  // Reset and verify direct </tool_call> closes cleanly.
  loom_serve_text_tool_constraint_reset(constraint);
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 2, open_ping));
  const int32_t close_call = Id("</tool_call>");
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 1, &close_call));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE);

  loom_serve_text_tool_constraint_free(constraint);
}

TEST_F(ToolConstraintTest, OpenSchemaToolReleasesArgKeyGracefully) {
  loom_serve_text_tool_constraint_t* constraint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_create(
      vocab_, loom_serve_text_tool_syntax_glm(),
      iree_make_cstring_view(kToolsJson), iree_allocator_system(),
      &constraint));

  const int32_t open_key[] = {Id("<tool_call>"), Id("open_tool"), Id("<"),
                              Id("arg"),         Id("_key"),      Id(">")};
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 6, open_key));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_VALUE);
  EXPECT_FALSE(loom_serve_text_tool_constraint_is_constrained(constraint));

  const int32_t close_call = Id("</tool_call>");
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 1, &close_call));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE);

  loom_serve_text_tool_constraint_free(constraint);
}

TEST_F(ToolConstraintTest, EmptyToolsAndMissingCharactersStayUnconstrained) {
  loom_serve_text_tool_constraint_t* empty_constraint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_create(
      vocab_, loom_serve_text_tool_syntax_glm(), iree_string_view_empty(),
      iree_allocator_system(), &empty_constraint));
  EXPECT_FALSE(
      loom_serve_text_tool_constraint_is_constrained(empty_constraint));
  EXPECT_EQ(loom_serve_text_tool_constraint_verification_stops(empty_constraint)
                .count,
            0u);
  loom_serve_text_tool_constraint_free(empty_constraint);

  // Tool name containing characters absent from the test vocabulary must never
  // produce an all-zero mask.
  const char* unspellable_tool = R"([
    {"type": "function", "function": {"name": "zzz_unspellable"}}
  ])";
  loom_serve_text_tool_constraint_t* fallback = nullptr;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_create(
      vocab_, loom_serve_text_tool_syntax_glm(),
      iree_make_cstring_view(unspellable_tool), iree_allocator_system(),
      &fallback));
  const int32_t open_call = Id("<tool_call>");
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(fallback, 1, &open_call));
  loom_serve_text_token_mask_t mask = {nullptr, 0};
  bool constrained = true;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      fallback, mask_storage_.data(), mask_storage_.size(), &mask,
      &constrained));
  EXPECT_FALSE(constrained);
  EXPECT_EQ(mask.words, nullptr);
  EXPECT_EQ(mask.word_count, 0u);
  loom_serve_text_tool_constraint_free(fallback);
}

TEST(ToolConstraintQwenXmlTest, ConstrainsByteLevelQwenXmlDelimiters) {
  // ByteLevel BPE encodes '\n' as U+010A ('Ċ' = 0xC4 0x8A).
  const char* kQwenTokenizerJson = R"({
    "added_tokens": [
      {"id": 0, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 1, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 2, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    ],
    "decoder": {
      "type": "ByteLevel",
      "add_prefix_space": false,
      "trim_offsets": true,
      "use_regex": true
    },
    "model": {
      "type": "BPE",
      "vocab": {
        "<|im_end|>": 0,
        "<tool_call>": 1,
        "</tool_call>": 2,
        "\u010a": 3,
        "<function=": 4,
        "</function>": 5,
        "<parameter=": 6,
        "</parameter>": 7,
        ">": 8,
        "shell": 9,
        "command": 10,
        "cmd": 11,
        "echo": 12
      },
      "merges": []
    }
  })";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(kQwenTokenizerJson), iree_allocator_system(),
      &tokenizer));
  loom_serve_text_tool_vocab_t* vocab = nullptr;
  IREE_ASSERT_OK(loom_serve_text_tool_vocab_create(
      tokenizer, 0, iree_allocator_system(), &vocab));

  loom_serve_text_tool_constraint_t* constraint = nullptr;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_create(
      vocab, loom_serve_text_tool_syntax_qwen_xml(),
      iree_make_cstring_view(kToolsJson), iree_allocator_system(),
      &constraint));

  std::vector<uint32_t> storage(loom_serve_text_tool_vocab_mask_words(vocab));
  const int32_t open_fn[] = {1, 3, 4};  // <tool_call>\n<function=
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 3, open_fn));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_TOOL_NAME);

  const int32_t select_shell_param[] = {9, 8, 3, 6};  // shell>\n<parameter=
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_consume(constraint, 4,
                                                         select_shell_param));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_ARG_KEY);

  loom_serve_text_token_mask_t mask = {nullptr, 0};
  bool constrained = false;
  IREE_ASSERT_OK(loom_serve_text_tool_constraint_fill_mask(
      constraint, storage.data(), storage.size(), &mask, &constrained));
  ASSERT_TRUE(constrained);
  EXPECT_TRUE(IsAllowed(mask, 10));   // command
  EXPECT_FALSE(IsAllowed(mask, 11));  // cmd

  const int32_t finish_call[] = {
      10, 8, 3,     // command>\n
      12,           // echo
      3,  7,        // \n</parameter>
      3,  5, 3, 2,  // \n</function>\n</tool_call>
  };
  IREE_ASSERT_OK(
      loom_serve_text_tool_constraint_consume(constraint, 10, finish_call));
  EXPECT_EQ(loom_serve_text_tool_constraint_state(constraint),
            LOOM_SERVE_TEXT_TOOL_CONSTRAINT_IDLE);

  loom_serve_text_tool_constraint_free(constraint);
  loom_serve_text_tool_vocab_free(vocab);
  iree_tokenizer_free(tokenizer);
}

}  // namespace
