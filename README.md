# TOEFL Coach

Textual TUI 練習，模擬新制 TOEFL Speaking 與 Writing 題型（見 `toefl-writing-speaking-spec.pdf`）：

**Speaking**

- **Listen and Repeat**：LLM 生成情境句組（由短到長）→ TTS 逐句唸（不顯示文字）→ 複誦錄音 → whisper 轉錄後按詞級相似度算 repeat accuracy + 流暢度指標，本地評分。
- **Take an Interview**：LLM 生成訪談情境 + 4 題（先事實經驗、後意見論證）→ TTS 逐題問答 → LLM 按官方四面向（Fluency / Intelligibility / Language Use / Organization）評 0–4 分。

**Writing**（計時作答，時間到自動交卷；`Ctrl+S` 提前交卷、`Esc` 中止）

- **Build a Sentence**（90 秒）：把打散的詞組排回正確句子，本地精確比對評分。
- **Write an Email**（7 分鐘）：依情境寫 email，LLM 按 0–5 rubric 評分。
- **Write for an Academic Discussion**（10 分鐘）：回應教授提問與同學貼文，LLM 按 0–5 rubric 評分。

## 安裝

```sh
uv sync
```

首次執行會下載模型（Kokoro TTS ~330MB、whisper base ~150MB）。

## 使用

先自行用 llama-swap / llama.cpp 啟動 OpenAI-compatible endpoint（預設 `http://localhost:8080/v1`），然後：

```sh
uv run main.py                             # Textual TUI：方向鍵選模式（口說 / 寫作 / 歷史），練完可再來一次
uv run main.py --copy                      # TUI，但 prompt 複製到剪貼簿貼給 ChatGPT/Claude
uv run main.py --llm-url http://localhost:9292/v1 --model qwen3-8b

# 非互動（腳本用）
uv run main.py practice --task repeat --topic "the campus library"
uv run main.py history
```

沒有設定檔；唯二可調的是 `--llm-url` 和 `--model`，預設值即可用。

警告和錯誤細節不會出現在畫面上，統一寫到 `debug.log`。

結果存在 `sessions/<timestamp>.json`（口說另存 `.wav`），TUI 的 History 或 `history` 子命令都能看歷次 Speaking / Writing 分數。

## 限制

- Intelligibility 用 whisper 的 ASR confidence 當發音清晰度 proxy，不是真正的發音評分（需要 pronunciation model）。
- Repeat accuracy 的 0–4 分段是簡單門檻值，非官方校準。
- Writing 為 5 句 Build a Sentence + 1 email + 1 discussion（共 7 題），非官方完整 12 題卷。
- LLM 由使用者自行啟動，程式不負責起模型（endpoint 沒起來會自動退回剪貼簿模式）。

# TOEFL Test Content

| Test Section | Task type                                                                                                     | Number of items | Approx. Base Time |
| ------------ | ------------------------------------------------------------------------------------------------------------- | --------------- | ----------------- |
| Reading      | Complete the Words, Read in Daily Life, Read an Academic Passage                                              | 50              | 30                |
| Listening    | Listen and Choose a Response, Listen to a Conversation, Listen to an Announcement, Listen to an Academic Talk | 47              | 29                |
| Writing      | Build a Sentence, Write an Email, Write for an Academic Discussion                                            | 12              | 23                |
| Speaking     | Listen and Repeat, Take an Interview                                                                          | 11              | 8                 |
