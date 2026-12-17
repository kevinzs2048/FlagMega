// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Runs llama.cpp on the CPU over the first TOKENS tokens of a text file and writes the named graph tensors as raw
// float32 files, one row per token. check_part.py compares the NPU with these files.
//
//   dump_ref.exe MODEL.gguf TEXT.txt TOKENS UBATCH OUT_DIR NAME[,NAME...]
//
// Build it into llama.cpp's bin directory (build_dump.ps1 does), so that it finds ggml-cpu.dll.
// Every token is marked as an output, so the last layer is computed for all tokens and not only the last one.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct dump_state {
    std::set<std::string>          names;
    std::string                    dir;
    std::map<std::string, FILE *>  files;
};

static bool on_tensor(ggml_tensor * t, bool ask, void * user) {
    auto & s = *(dump_state *) user;
    const bool want = s.names.count(t->name) > 0;
    if (ask || !want) return want;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        fprintf(stderr, "%s: not a contiguous float32 tensor, skipped\n", t->name);
        return true;
    }
    std::vector<char> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    FILE *& f = s.files[t->name];
    if (!f) f = fopen((s.dir + "/" + t->name + ".f32").c_str(), "wb");
    fwrite(bytes.data(), 1, bytes.size(), f);
    printf("%s [%lld %lld %lld %lld]\n", t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
           (long long) t->ne[3]);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s MODEL.gguf TEXT.txt TOKENS UBATCH OUT_DIR NAME[,NAME...]\n", argv[0]);
        return 2;
    }
    dump_state s;
    s.dir = argv[5];
    {
        std::stringstream ss(argv[6]);
        for (std::string x; std::getline(ss, x, ',');) s.names.insert(x);
    }

    llama_backend_init();
    ggml_backend_load_all();  // ggml-cpu.dll next to this program, or on GGML_BACKEND_PATH
    // CPU only: do not load ggml-flagos even if GGML_BACKEND_PATH points at it.
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;

    std::ifstream in(argv[2], std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    const std::string t = text.str();
    std::vector<llama_token> tok(t.size() + 16);
    int n = llama_tokenize(llama_model_get_vocab(model), t.data(), (int) t.size(), tok.data(), (int) tok.size(), true,
                           true);
    const int want = atoi(argv[3]);
    if (n < want) {
        fprintf(stderr, "the text has only %d tokens\n", n);
        return 4;
    }
    n = want;
    {
        FILE * f = fopen((s.dir + "/tokens.i32").c_str(), "wb");
        fwrite(tok.data(), 4, n, f);
        fclose(f);
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = (n + 255) / 256 * 256;
    cp.n_batch = n;
    cp.n_ubatch = atoi(argv[4]);
    cp.n_threads = cp.n_threads_batch = 8;
    cp.cb_eval = on_tensor;
    cp.cb_eval_user_data = &s;
    cp.offload_kqv = false;
    cp.op_offload = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 5;

    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; i++) {
        b.token[i] = tok[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    const int rc = llama_decode(ctx, b);
    printf("llama_decode returned %d\n", rc);
    for (auto & kv : s.files) fclose(kv.second);
    llama_free(ctx);
    llama_model_free(model);
    return rc;
}
