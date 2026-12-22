// Raw logits of a text from llama.cpp or a fork of it, loaded with the same options as its server.
// usage: rawlogits JOBS [server options]     JOBS: lines of "ids-file from mode out-file", mode = prompt (one block) or decode (from `from` on one by one)
// Writes one row of float32 per position from `from` to the last token.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static bool run(llama_context * ctx, llama_batch & b, const std::vector<llama_token> & ids, size_t at, size_t n, size_t from, int vocab, FILE * out) {
    b.n_tokens = (int32_t) n;
    for (size_t i = 0; i < n; i++) {
        b.token[i] = ids[at + i]; b.pos[i] = (llama_pos) (at + i); b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = at + i >= from;
    }
    if (int r = llama_decode(ctx, b)) { fprintf(stderr, "decode failed: %d\n", r); return false; }
    for (size_t i = 0; i < n; i++) if (at + i >= from) {
        const float * l = llama_get_logits_ith(ctx, (int32_t) i);
        if (!l || fwrite(l, 4, vocab, out) != (size_t) vocab) { fprintf(stderr, "no logits\n"); return false; }
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    std::string jobs = argv[1];
    std::vector<char *> args{argv[0]};
    for (int i = 2; i < argc; i++) args.push_back(argv[i]);
    common_init();
    common_params params;
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_SERVER)) return 1;
    llama_backend_init();
    llama_numa_init(params.numa);
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) { fprintf(stderr, "could not load\n"); return 1; }
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(init->model()));
    size_t most = llama_n_batch(ctx);
    llama_batch b = llama_batch_init((int32_t) most, 0, 1);
    std::ifstream list(jobs);
    std::string line;
    while (std::getline(list, line)) {
        // fields are separated by tabs, because paths may have spaces
        std::stringstream s(line); std::string file, from_s, mode, name;
        if (!std::getline(s, file, '\t') || !std::getline(s, from_s, '\t') || !std::getline(s, mode, '\t') || !std::getline(s, name, '\t')) continue;
        std::ifstream f(file); std::vector<llama_token> ids; std::string w;
        for (char c; f.get(c);) { if (c >= '0' && c <= '9') w += c; else if (!w.empty()) { ids.push_back(std::stoi(w)); w.clear(); } }
        if (!w.empty()) ids.push_back(std::stoi(w));
        size_t from = std::stoul(from_s), split = mode == "decode" ? from : ids.size();
        FILE * out = fopen(name.c_str(), "wb");
        if (!out || ids.empty()) { fprintf(stderr, "cannot use %s\n", line.c_str()); return 1; }
        llama_memory_clear(llama_get_memory(ctx), true);
        auto t = std::chrono::steady_clock::now();
        for (size_t at = 0; at < split; at += most) if (!run(ctx, b, ids, at, std::min(most, split - at), from, vocab, out)) return 1;
        for (size_t at = split; at < ids.size(); at++) if (!run(ctx, b, ids, at, 1, from, vocab, out)) return 1;
        fclose(out);
        printf("rawlogits: %s, %zu tokens, from %zu, %s, %.1f s\n", name.c_str(), ids.size(), from, mode.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        fflush(stdout);
    }
    return 0;
}
