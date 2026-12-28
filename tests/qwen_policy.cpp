// Feed the production C++ policy synthetic prefixes and weights without
// a model, a GPU, a llama.cpp checkout, or a running server.
#include "qrouter-policy.h"

#include <iostream>
#include <utility>

using namespace qwen;

int main(int argc, char ** argv) {
    if (argc != 3) {
        return 2;
    }
    try {
        if (std::string(argv[1]) == "prefix") {
            Lexicon lex;
            lex.load(argv[2]);
            for (int h = 1; h < H; ++h) {
                lex.load_ids(argv[2], h);
            }
            int count, pos, id;
            std::cin >> count >> pos;
            TokenIds history;
            while (std::cin >> id) {
                history.push_back(id);
            }
            require(count > 0 && pos >= count && pos < int(history.size()), "Invalid test prefix");
            lex.begin(history.data(), count);
            float x[F];
            lex.features(history.data(), pos, history[pos], x);
            std::cout.write(reinterpret_cast<char *>(x), sizeof(x));
        } else if (std::string(argv[1]) == "policy") {
            Policy policy;
            policy.load(argv[2]);
            float input[N + D];
            std::cin.read(reinterpret_cast<char *>(input), sizeof(input));
            require(std::cin.good(), "Incomplete test state");
            for (const auto & range : {std::pair{0, H}, std::pair{0, 2}, std::pair{2, H}}) {
                float row[H + 1];
                row[H] = float(policy.choose(input, range.first, range.second, row));
                std::cout.write(reinterpret_cast<char *>(row), sizeof(row));
            }
        } else {
            return 2;
        }
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
