// Golden oracle for the qwen35 port: dump what llama.cpp produces for one prompt.
//
//   dump_logits <model.gguf> <prompt> <n_generate> <out.bin>
//
// Prints the prompt token ids and the greedy continuation on stdout, and writes the
// float32 logits of the last prompt position (n_vocab values, little endian) to out.bin.
// Built against the PrismML llama.cpp fork; see README.md in this directory.

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <model.gguf> <prompt> <n_generate> <out.bin>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * prompt     = argv[2];
    const int    n_generate = atoi(argv[3]);
    const char * out_path   = argv[4];

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;  // Metal, same offload llama-cli uses

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "failed to load %s\n", model_path);
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 512;
    cparams.n_batch = 512;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "failed to create context\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens(strlen(prompt) + 16);
    int32_t n = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), tokens.data(),
                               (int32_t) tokens.size(), /*add_special*/ false, /*parse_special*/ true);
    if (n < 0) {
        tokens.resize(-n);
        n = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), tokens.data(),
                           (int32_t) tokens.size(), false, true);
    }
    if (n <= 0) {
        fprintf(stderr, "tokenize failed (%d)\n", n);
        return 1;
    }
    tokens.resize(n);

    printf("prompt_ids: [");
    for (int32_t i = 0; i < n; i++) printf("%s%d", i ? ", " : "", tokens[i]);
    printf("]\n");

    llama_batch batch = llama_batch_get_one(tokens.data(), n);
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }

    const float * logits = llama_get_logits_ith(ctx, n - 1);
    FILE * f = fopen(out_path, "wb");
    if (f == nullptr) {
        fprintf(stderr, "cannot write %s\n", out_path);
        return 1;
    }
    fwrite(logits, sizeof(float), (size_t) n_vocab, f);
    fclose(f);

    // top-5 of the last prompt position, then a greedy continuation
    int best[5] = {-1, -1, -1, -1, -1};
    for (int32_t i = 0; i < n_vocab; i++) {
        for (int k = 0; k < 5; k++) {
            if (best[k] < 0 || logits[i] > logits[best[k]]) {
                for (int m = 4; m > k; m--) best[m] = best[m - 1];
                best[k] = i;
                break;
            }
        }
    }
    printf("top5: [");
    for (int k = 0; k < 5; k++) printf("%s[%d, %.6f]", k ? ", " : "", best[k], logits[best[k]]);
    printf("]\n");

    printf("greedy: [%d", best[0]);
    llama_token next = best[0];
    for (int i = 0; i < n_generate; i++) {
        llama_batch one = llama_batch_get_one(&next, 1);
        if (llama_decode(ctx, one) != 0) {
            fprintf(stderr, "decode failed at step %d\n", i);
            return 1;
        }
        const float * lg = llama_get_logits_ith(ctx, 0);
        int arg = 0;
        for (int32_t v = 1; v < n_vocab; v++) {
            if (lg[v] > lg[arg]) arg = v;
        }
        next = arg;
        printf(", %d", arg);
    }
    printf("]\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
