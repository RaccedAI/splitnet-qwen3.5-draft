// The top K logits of a GGUF at every generated position of recorded rollouts, for a replay of the file the mesh
// would load (draftkit/replay.py, gguf_topk, which builds this against <llama.cpp>/build on first use):
//   gguf-topk MODEL.gguf IN OUT K
// IN:  int32s, per rollout: its prompt tokens P, its generated tokens T, then the P + T ids
// OUT: per generated position, in order: K int32 ids, then K float32 logits, highest first (ties to the lower id)
// The model reads prompt + text as the PyTorch replay does: no token is added, and the position that predicts the
// j-th generated token is P - 1 + j.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s MODEL.gguf IN OUT K\n", argv[0]);
        return 2;
    }
    const int K = atoi(argv[4]), B = 512;
    std::vector<int32_t> in;
    FILE * f = fopen(argv[2], "rb");
    if (!f) {
        perror(argv[2]);
        return 1;
    }
    int32_t buf[65536];
    for (size_t n; (n = fread(buf, 4, 65536, f)) > 0;) in.insert(in.end(), buf, buf + n);
    fclose(f);
    int32_t longest = 0;
    for (size_t i = 0; i + 1 < in.size(); i += 2 + in[i] + in[i + 1]) longest = std::max(longest, in[i] + in[i + 1]);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = longest;
    cp.n_batch = cp.n_ubatch = B;
    llama_context * ctx = model ? llama_init_from_model(model, cp) : nullptr;
    FILE * out = fopen(argv[3], "wb");
    if (!ctx || !out) {
        fprintf(stderr, "could not load %s or open %s\n", argv[1], argv[3]);
        return 1;
    }
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::vector<int32_t> idx(V), ids(K);
    std::vector<float> vals(K);
    for (size_t i = 0; i + 1 < in.size();) {
        const int P = in[i], T = in[i + 1], n = P + T - 1;  // the last generated token predicts nothing recorded
        const int32_t * tok = &in[i + 2];
        i += 2 + P + T;
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int off = 0; off < n; off += B) {
            const int m = std::min(B, n - off);
            llama_batch_ext_clear(batch);
            for (int j = 0; j < m; j++) {
                llama_pos pos = off + j;
                const int b = llama_batch_ext_add_token(batch, 0, tok[off + j]);
                if (b != j || !llama_batch_ext_set_pos(batch, b, &pos) ||
                    !llama_batch_ext_set_output_logits(batch, b, off + j >= P - 1)) {
                    fprintf(stderr, "could not add token %d of a batch\n", j);
                    return 1;
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                fprintf(stderr, "llama_process failed\n");
                return 1;
            }
            for (int j = std::max(0, P - 1 - off); j < m; j++) {
                const float * lg = llama_get_logits_ith(ctx, j);
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [lg](int32_t a, int32_t b) {
                    return lg[a] > lg[b] || (lg[a] == lg[b] && a < b);
                });
                for (int k = 0; k < K; k++) {
                    ids[k] = idx[k];
                    vals[k] = lg[idx[k]];
                }
                fwrite(ids.data(), 4, K, out);
                fwrite(vals.data(), 4, K, out);
            }
        }
    }
    if (fclose(out)) {
        perror(argv[3]);
        return 1;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
