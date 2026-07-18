//
//  Author: Mahdi Gheysari
//

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include "CardFeatureExtractor.hpp"
#include "CropSiftAnalyzer.hpp"
#include "RoundAnalyzer.hpp"
#include "TemplateAnalyzer.hpp"
namespace fs = std::filesystem;

// Step 1 gives us the frames and, on each frame, the card regions it cut out
// with their sift descriptors. Both readers below work on that same pass: the
// crop reader uses the regions, the template reader uses the full frame.
static int roundNumber(const fs::path& p) {
    std::string stem = p.stem().string(), last;
    for (size_t i = 0; i < stem.size();) {
        if (std::isdigit((unsigned char)stem[i])) {
            std::string run;
            while (i < stem.size() && std::isdigit((unsigned char)stem[i])) run += stem[i++];
            last = run;
        } else ++i;
    }
    return last.empty() ? -1 : std::stoi(last);
}

static bool readable(const RoundResult& r) {
    return r.north.valid() && r.south.valid();
}

static int filledRounds(const std::vector<RoundResult>& results) {
    int n = 0;
    for (const auto& r : results) if (readable(r)) n++;
    return n;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: step2 <referenceDir> <gameVideoDir> <out.csv>\n";
        return 1;
    }
    const std::string referenceDir = argv[1];

    std::vector<fs::path> clips;
    for (const auto& entry : fs::directory_iterator(argv[2])) {
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        if (ext == ".mp4" || ext == ".mov" || ext == ".avi") clips.push_back(entry.path());
    }
    std::sort(clips.begin(), clips.end(),
              [](const fs::path& a, const fs::path& b) { return roundNumber(a) < roundNumber(b); });
    if (clips.empty()) { std::cerr << "no clips in " << argv[2] << "\n"; return 1; }

    std::vector<RoundResult> bySift(clips.size()), byTemplate(clips.size());
    for (size_t i = 0; i < clips.size(); ++i)
        bySift[i].round = byTemplate[i].round = (int)i + 1;

    // the clips don't depend on each other so we just do them in parallel.
    // half of the cores, otherwise the pc becomes unusable while it runs.
    unsigned cores = std::thread::hardware_concurrency();
    if (cores == 0) cores = 1;
    unsigned workers = (cores > 2) ? cores / 2 : 1;
    if (const char* env = std::getenv("BRISCOLA_THREADS")) {
        int v = std::atoi(env);
        if (v > 0) workers = (unsigned)v;
    }
    workers = std::min<unsigned>(workers, (unsigned)clips.size());
    std::cout << "using " << workers << " worker threads" << std::endl;
    cv::setNumThreads(1);

    std::atomic<size_t> next{0};
    std::mutex logMutex;
    auto work = [&]() {
        CardFeatureExtractor extractor;
        CropSiftAnalyzer sift(referenceDir);
        TemplateAnalyzer templ(referenceDir);
        for (;;) {
            size_t i = next++;
            if (i >= clips.size()) break;
            int round = (int)i + 1;
            {
                std::lock_guard<std::mutex> lock(logMutex);
                std::cout << "Round " << round << ": " << clips[i].filename().string()
                          << " ..." << std::endl;
            }
            std::vector<FrameData> frames;
            try { frames = extractor.processVideo(clips[i].string()); }
            catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(logMutex);
                std::cout << "  round " << round << " step1 error: " << e.what() << std::endl;
                continue;
            }
            try { bySift[i] = sift.analyze(frames, round); }
            catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(logMutex);
                std::cout << "  round " << round << " sift error: " << e.what() << std::endl;
            }
            try { byTemplate[i] = templ.analyze(frames, round); }
            catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(logMutex);
                std::cout << "  round " << round << " template error: " << e.what() << std::endl;
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned w = 0; w < workers; ++w) pool.emplace_back(work);
    for (auto& t : pool) t.join();

    // Which strategy do we trust for this game? The briscola is one single card
    // for all the game, so the strategy that is really reading the table says the
    // same briscola every round and the one that is guessing says random things.
    // Counting how many rounds each one filled does NOT work: on game4 sift fills
    // them all too, just with wrong cards (19/40 against 35/40 of the template).
    auto briscolaVote = [](const std::vector<RoundResult>& rs) {
        std::map<std::tuple<int, std::string>, int> votes;
        for (const auto& r : rs)
            if (r.briscola.valid()) votes[{r.briscola.rank, r.briscola.suit}]++;
        Card modal; int best = 0, total = 0;
        for (const auto& [key, count] : votes) {
            total += count;
            if (count > best) { best = count; modal = {std::get<0>(key), std::get<1>(key)}; }
        }
        double consistency = total ? (double)best / total : 0.0;
        return std::make_tuple(modal, consistency, best);
    };
    auto [brisSift, consSift, votesSift]     = briscolaVote(bySift);
    auto [brisTempl, consTempl, votesTempl]  = briscolaVote(byTemplate);
    const bool useTemplate = consTempl > consSift;
    std::cout << "briscola consistency: crop-SIFT " << consSift << " (" << brisSift.rank
              << "-" << brisSift.suit << "), template " << consTempl << " ("
              << brisTempl.rank << "-" << brisTempl.suit << ")" << std::endl;
    std::cout << "briscola from: " << (useTemplate ? "template" : "crop-SIFT")
              << ", played cards from: crop-SIFT" << std::endl;

    // Two separate decisions, they used to be one and that was wrong. Reading
    // the played cards is a different job from reading the briscola: on game3
    // the template names the briscola perfectly but then reads the played cards
    // very badly, because on the cloth its segmentation barely finds anything.
    // So the played cards always come from the crop reader, which is the better
    // one, and only the briscola follows the consistency vote.
    std::vector<RoundResult>& results = bySift;
    std::vector<RoundResult>& other   = byTemplate;
    Card briscola = useTemplate ? brisTempl : brisSift;

    for (size_t i = 0; i < results.size(); ++i)
        if (!readable(results[i]) && readable(other[i])) results[i] = other[i];
    for (auto& r : results) if (briscola.valid()) r.briscola = briscola;

    std::ofstream out(argv[3]);
    out << "Round,North_Number,North_Suit,South_Number,South_Suit,"
           "Briscola_Number,Briscola_Suit,Leader\n";
    for (const auto& r : results)
        out << r.round << ',' << r.north.rank << ',' << r.north.suit << ','
            << r.south.rank << ',' << r.south.suit << ','
            << r.briscola.rank << ',' << r.briscola.suit << ',' << r.leader << '\n';
    std::cout << "wrote " << argv[3] << std::endl;
    return 0;
}
