// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// dumplogits MODEL OUT N THREADS [FA 0|1] [PREFILL 0|1] [TOKENS.txt]: llama.cpp next-token logits of the first N tokens
// of TOKENS.txt (whitespace-separated ids), else of the fixed sequence 1000 + (i * 7919) % 20000, from an empty
// context. CPU only, or with DUMP_HTP=1 the Hexagon backend (HTP0-2, the routed experts of a MoE model on the CPU as
// with -ot exps=CPU). One decode call per token (PREFILL 0) or the whole sequence in one batch with logits for every
// row (PREFILL 1). Writes N x n_vocab FP32 rows.
#include "llama.h"
#include "ggml-backend.h"
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: dumplogits MODEL OUT N THREADS [FA] [PREFILL]\n"); return 2; }
    const int n = atoi(argv[3]), threads = atoi(argv[4]);
    const int fa = argc > 5 ? atoi(argv[5]) : 1, batch = argc > 6 ? atoi(argv[6]) : 0;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    static ggml_backend_dev_t none[1] = {nullptr};
    static ggml_backend_dev_t htp[4] = {nullptr, nullptr, nullptr, nullptr};
    static llama_model_tensor_buft_override overrides[2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    const char *use_htp = getenv("DUMP_HTP");  // llama.cpp Hexagon: HTP0-2, the routed experts on the CPU (-ot exps=CPU)
    if (use_htp && *use_htp == '1') {
        ggml_backend_load_all();
        const char *names[3] = {"HTP0", "HTP1", "HTP2"};
        for (int i = 0; i < 3; ++i) {
            htp[i] = ggml_backend_dev_by_name(names[i]);
            if (!htp[i]) { fprintf(stderr, "no device %s\n", names[i]); return 7; }
        }
        overrides[0] = {"exps", ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))};
        mp.devices = htp;
        mp.tensor_buft_overrides = overrides;
        mp.n_gpu_layers = 99;
    } else {
        mp.devices = none;
        mp.n_gpu_layers = 0;
    }
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    llama_context_params cp = llama_context_default_params();
    // The context the sequence needs; one-token batches unless PREFILL (smaller Hexagon buffers: the board maps
    // each one whole, and a 4608-token context with 512-token batches no longer fits beside Q8_0 weights).
    cp.n_ctx = (n + 255) / 256 * 256; cp.n_batch = cp.n_ubatch = batch ? n : 1;
    cp.n_threads = threads; cp.n_threads_batch = threads;
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> tokens(n);
    if (argc > 7) {
        FILE *f = fopen(argv[7], "r");
        for (int i = 0; i < n; ++i) if (fscanf(f, "%d", &tokens[i]) != 1) return 6;
        fclose(f);
    } else {
        for (int i = 0; i < n; ++i) tokens[i] = 1000 + (i * 7919) % 20000;
    }
    FILE *out = fopen(argv[2], "wb");
    if (batch) {
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) { b.token[i] = tokens[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        b.n_tokens = n;
        if (llama_decode(ctx, b)) return 5;
        for (int i = 0; i < n; ++i) fwrite(llama_get_logits_ith(ctx, i), 4, vocab, out);
        llama_batch_free(b);
    } else {
        for (int i = 0; i < n; ++i) {
            if (llama_decode(ctx, llama_batch_get_one(&tokens[i], 1))) return 5;
            fwrite(llama_get_logits_ith(ctx, -1), 4, vocab, out);
        }
    }
    fclose(out);
    fprintf(stderr, "wrote %d x %d\n", n, vocab);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
