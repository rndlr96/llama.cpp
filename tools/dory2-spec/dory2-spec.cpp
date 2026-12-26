#include "common.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static llama_token argmax_logits(const float * logits, int n_vocab) {
    int best_id = 0;
    float best_val = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return best_id;
}

static llama_batch make_single_batch(llama_token tok, llama_pos pos, llama_seq_id seq_id) {
    llama_batch b = llama_batch_init(1, 0, 1);
    b.n_tokens = 1;
    b.token[0] = tok;
    b.pos[0] = pos;
    b.n_seq_id[0] = 1;
    b.seq_id[0][0] = seq_id;
    b.logits[0] = 1;
    return b;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf> [n_gen=64] [draft_len=4]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const int n_gen = argc > 2 ? atoi(argv[2]) : 64;
    const int D     = argc > 3 ? atoi(argv[3]) : 4;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const char * prompt = "Write a Python function to implement binary search and explain its time complexity.";
    std::vector<llama_token> prompt_toks(256);
    int n_prompt = llama_tokenize(vocab, prompt, strlen(prompt), prompt_toks.data(), prompt_toks.size(), true, true);
    prompt_toks.resize(n_prompt);

    auto run_baseline = [&]() -> std::vector<llama_token> {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 2048;
        cparams.n_batch = 512;
        cparams.n_seq_max = 1;
        llama_context * ctx = llama_init_from_model(model, cparams);
        llama_model_dory2_set_draft(model, false);

        llama_batch pb = llama_batch_init(n_prompt, 0, 1);
        pb.n_tokens = n_prompt;
        for (int i = 0; i < n_prompt; ++i) {
            pb.token[i] = prompt_toks[i];
            pb.pos[i] = i;
            pb.n_seq_id[i] = 1;
            pb.seq_id[i][0] = 0;
            pb.logits[i] = (i == n_prompt - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, pb) != 0) { fprintf(stderr, "prefill failed\n"); exit(1); }
        llama_batch_free(pb);

        std::vector<llama_token> out;
        out.reserve(n_gen);
        llama_token cur = argmax_logits(llama_get_logits_ith(ctx, n_prompt - 1), n_vocab);
        out.push_back(cur);

        auto t0 = std::chrono::steady_clock::now();
        for (int step = 1; step < n_gen; ++step) {
            llama_batch b = make_single_batch(cur, n_prompt + step - 1, 0);
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
            llama_batch_free(b);
            cur = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab);
            out.push_back(cur);
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        printf("[Baseline 4-loop] %d tokens in %.3f s -> %.2f tok/s\n", n_gen - 1, dt, (n_gen - 1) / dt);
        llama_free(ctx);
        return out;
    };

    auto run_speculative = [&]() -> std::vector<llama_token> {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 2048;
        cparams.n_batch = 512;
        cparams.n_seq_max = 3;
        llama_context * ctx = llama_init_from_model(model, cparams);
        llama_memory_t mem = llama_get_memory(ctx);
        llama_model_dory2_set_draft(model, false);

        llama_batch pb = llama_batch_init(n_prompt, 0, 1);
        pb.n_tokens = n_prompt;
        for (int i = 0; i < n_prompt; ++i) {
            pb.token[i] = prompt_toks[i];
            pb.pos[i] = i;
            pb.n_seq_id[i] = 1;
            pb.seq_id[i][0] = 0;
            pb.logits[i] = (i == n_prompt - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, pb) != 0) { fprintf(stderr, "spec prefill failed\n"); exit(1); }
        llama_batch_free(pb);

        std::vector<llama_token> out;
        out.reserve(n_gen + D);
        llama_token last_tok = argmax_logits(llama_get_logits_ith(ctx, n_prompt - 1), n_vocab);
        out.push_back(last_tok);
        int pos = n_prompt; // position of last_tok (not yet fed to seq 0)

        int total_drafted = 0;
        int total_accepted = 0;
        int verify_calls = 0;

        auto t0 = std::chrono::steady_clock::now();
        while ((int) out.size() < n_gen) {
            const int cur_D = std::min(D, n_gen - (int) out.size());
            // 1. Copy seq 0 -> seq 1 for 1-loop drafting
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            llama_model_dory2_set_draft(model, true);

            std::vector<llama_token> draft(cur_D);
            llama_token d_in = last_tok;
            for (int i = 0; i < cur_D; ++i) {
                llama_batch db = make_single_batch(d_in, pos + i, 1);
                if (llama_decode(ctx, db) != 0) { fprintf(stderr, "draft decode failed\n"); exit(1); }
                llama_batch_free(db);
                d_in = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab);
                draft[i] = d_in;
            }
            total_drafted += cur_D;

            // 2. Backup seq 0 -> seq 2 before 4-loop verification
            llama_memory_seq_cp(mem, 0, 2, -1, -1);
            llama_model_dory2_set_draft(model, false);

            llama_batch vb = llama_batch_init(cur_D + 1, 0, 1);
            vb.n_tokens = cur_D + 1;
            vb.token[0] = last_tok;
            vb.pos[0] = pos;
            vb.n_seq_id[0] = 1;
            vb.seq_id[0][0] = 0;
            vb.logits[0] = 1;
            for (int i = 0; i < cur_D; ++i) {
                vb.token[i + 1] = draft[i];
                vb.pos[i + 1] = pos + 1 + i;
                vb.n_seq_id[i + 1] = 1;
                vb.seq_id[i + 1][0] = 0;
                vb.logits[i + 1] = 1;
            }
            if (llama_decode(ctx, vb) != 0) { fprintf(stderr, "verify decode failed\n"); exit(1); }
            llama_batch_free(vb);
            verify_calls++;

            int n_acc = 0;
            llama_token next_tok = 0;
            for (int i = 0; i < cur_D; ++i) {
                llama_token target_tok = argmax_logits(llama_get_logits_ith(ctx, i), n_vocab);
                if (target_tok == draft[i]) {
                    out.push_back(target_tok);
                    n_acc++;
                    total_accepted++;
                } else {
                    next_tok = target_tok;
                    break;
                }
            }
            if (n_acc == cur_D) {
                next_tok = argmax_logits(llama_get_logits_ith(ctx, cur_D), n_vocab);
                out.push_back(next_tok);
                pos += cur_D + 1;
            } else {
                // Rollback seq 0 to backup seq 2 and replay [last_tok, draft[0..n_acc-1]]
                out.push_back(next_tok);
                llama_memory_seq_rm(mem, 0, -1, -1);
                llama_memory_seq_cp(mem, 2, 0, -1, -1);
                llama_batch rb = llama_batch_init(n_acc + 1, 0, 1);
                rb.n_tokens = n_acc + 1;
                rb.token[0] = last_tok;
                rb.pos[0] = pos;
                rb.n_seq_id[0] = 1;
                rb.seq_id[0][0] = 0;
                rb.logits[0] = 0;
                for (int i = 0; i < n_acc; ++i) {
                    rb.token[i + 1] = draft[i];
                    rb.pos[i + 1] = pos + 1 + i;
                    rb.n_seq_id[i + 1] = 1;
                    rb.seq_id[i + 1][0] = 0;
                    rb.logits[i + 1] = 0;
                }
                if (llama_decode(ctx, rb) != 0) { fprintf(stderr, "replay failed\n"); exit(1); }
                llama_batch_free(rb);
                pos += n_acc + 1;
            }
            last_tok = next_tok;
            llama_memory_seq_rm(mem, 1, -1, -1);
            llama_memory_seq_rm(mem, 2, -1, -1);
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        printf("[Speculative 1->4 loop, D=%d] %zu tokens in %.3f s -> %.2f tok/s (accept=%d/%d = %.1f%%, verifys=%d)\n",
               D, out.size() - 1, dt, (out.size() - 1) / dt,
               total_accepted, total_drafted, 100.0 * total_accepted / std::max(1, total_drafted), verify_calls);
        llama_free(ctx);
        return out;
    };

    auto b_toks = run_baseline();
    auto s_toks = run_speculative();
    int match = 0;
    for (size_t i = 0; i < std::min(b_toks.size(), s_toks.size()); ++i) {
        if (b_toks[i] == s_toks[i]) match++;
        else {
            printf("First mismatch at %zu: baseline=%d spec=%d\n", i, b_toks[i], s_toks[i]);
            break;
        }
    }
    printf("Greedy parity: %d/%zu tokens exact match!\n", match, b_toks.size());

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
