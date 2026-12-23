#pragma once
// Shared C++17 host utilities for libcutea_cuda.so (GPU) and libcutea_cpu.so (CPU):
// model constants, CUTEA001 binary header, RAII mmap, token table, FASTA I/O, error helpers.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace cutea_common {

constexpr int C_DIM = 1280;
constexpr int N_HEADS = 20;
constexpr int HEAD_DIM = 64;
constexpr int N_LAYERS = 33;
constexpr int FFN_DIM = 5120;
constexpr int VOCAB_SIZE = 33;
constexpr int CODEBOOK_SIZE = 20;
constexpr size_t ALIGN = 256;
constexpr float SMOOTH_ALPHA = 0.50f;

constexpr uint32_t DH256_SIGNS[8] = {
  0x9e3779b9u, 0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu,
  0x165667b1u, 0xd3a2646cu, 0xfd7046c5u, 0xb55a4f09u
};

constexpr float ESM2_INV_FREQ_HOST[32] = {
  1.0000000000000000e+00f, 7.4989420175552368e-01f, 5.6234133243560791e-01f, 4.2169651389122009e-01f,
  3.1622776389122009e-01f, 2.3713736236095428e-01f, 1.7782793939113617e-01f, 1.3335214555263519e-01f,
  1.0000000149011612e-01f, 7.4989423155784607e-02f, 5.6234132498502731e-02f, 4.2169649153947830e-02f,
  3.1622774899005890e-02f, 2.3713737726211548e-02f, 1.7782794311642647e-02f, 1.3335214927792549e-02f,
  9.9999997764825821e-03f, 7.4989423155784607e-03f, 5.6234132498502731e-03f, 4.2169648222625256e-03f,
  3.1622776295989752e-03f, 2.3713738191872835e-03f, 1.7782794311642647e-03f, 1.3335214462131262e-03f,
  9.9999993108212948e-04f, 7.4989424319937825e-04f, 5.6234130170196295e-04f, 4.2169648804701865e-04f,
  3.1622776878066361e-04f, 2.3713736445643008e-04f, 1.7782793585211039e-04f, 1.3335213996469975e-04f
};

struct TeaWeightHeader {
  char magic[8];
  uint32_t version;
  uint32_t vocab_size;
  uint32_t hidden_size;
  uint32_t num_layers;
  uint32_t num_heads;
  uint32_t ffn_size;
  uint32_t codebook_size;
  uint32_t tea_hidden;
  float layer_norm_eps;
  float token_dropout_scale;
  uint32_t flags;
  uint32_t reserved[3];
};
static_assert(sizeof(TeaWeightHeader) == 64, "TeaWeightHeader must be 64 bytes");

inline bool validateWeightHeader(const void* data, size_t size, TeaWeightHeader& hdr) {
  if (size < sizeof(TeaWeightHeader)) throw std::runtime_error("weights file too small");
  memcpy(&hdr, data, sizeof(TeaWeightHeader));
  if (memcmp(hdr.magic, "CUTEA001", 8) != 0 || (hdr.version != 1 && hdr.version != 2))
    throw std::runtime_error("invalid weights header magic/version");
  if (hdr.vocab_size != VOCAB_SIZE || hdr.hidden_size != C_DIM || hdr.num_layers != N_LAYERS ||
      hdr.num_heads != N_HEADS || hdr.ffn_size != FFN_DIM || hdr.codebook_size != CODEBOOK_SIZE ||
      hdr.tea_hidden != C_DIM)
    throw std::runtime_error("unexpected model dimensions in weights file");
  return (hdr.version >= 2) && ((hdr.flags & 2u) != 0);
}

struct MappedFile {
  void* ptr = nullptr;
  size_t size = 0;

  MappedFile() = default;
  explicit MappedFile(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open file: " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0) {
      close(fd);
      throw std::runtime_error("fstat failed: " + path);
    }
    size = (size_t)st.st_size;
    if (size > 0) {
      ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
      if (ptr == MAP_FAILED) {
        close(fd);
        ptr = nullptr;
        throw std::runtime_error("mmap failed: " + path);
      }
      madvise(ptr, size, MADV_SEQUENTIAL);
    }
    close(fd);
  }
  ~MappedFile() {
    if (ptr) munmap(ptr, size);
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
};

struct SeqRecord {
  std::string id;
  std::string seq;
};

inline uint8_t AA_TO_TOKEN[256];
alignas(64) inline float DH256_SIGN_F32[256];

inline void initTables() {
  static std::once_flag once;
  std::call_once(once, []() {
    for (int i = 0; i < 256; ++i) {
      AA_TO_TOKEN[i] = 3;
      DH256_SIGN_F32[i] = ((DH256_SIGNS[i >> 5] >> (i & 31)) & 1u) ? -1.f : 1.f;
    }
    const char* esm = "LAGVSERTIDPKQNFYMHWCX";
    for (int i = 0; esm[i]; ++i) AA_TO_TOKEN[(unsigned char)esm[i]] = (uint8_t)(4 + i);
    for (char c : std::string("UZOBJ")) AA_TO_TOKEN[(unsigned char)c] = 24;
  });
}

inline unsigned char normalizeAaChar(char ch) {
  unsigned char u = (unsigned char)ch;
  if (u >= 'a' && u <= 'z') u = (unsigned char)(u - 'a' + 'A');
  if (!(u >= 'A' && u <= 'Z'))
    throw std::runtime_error("expected nonempty ungapped ASCII amino-acid sequences");
  return u;
}

inline void setErr(char* buf, int len, const char* msg) {
  if (!buf || len <= 0) return;
  snprintf(buf, (size_t)len, "%s", msg ? msg : "unknown error");
}

inline std::vector<SeqRecord> readFastaFast(const std::string& path) {
  MappedFile mf(path);
  if (mf.size == 0) throw std::runtime_error("input FASTA is empty");
  const char* data = static_cast<const char*>(mf.ptr);
  const char* end = data + mf.size;

  std::vector<SeqRecord> records;
  records.reserve(2048);
  std::unordered_set<std::string> seen;
  seen.reserve(2048);

  const char* p = data;
  while (p < end) {
    const char* nl = static_cast<const char*>(memchr(p, '\n', (size_t)(end - p)));
    const char* lend = nl ? nl : end;
    const char* ltrim = lend;
    if (ltrim > p && ltrim[-1] == '\r') --ltrim;
    if (ltrim > p) {
      if (*p == '>') {
        const char* s = p + 1;
        while (s < ltrim && (*s == ' ' || *s == '\t')) ++s;
        const char* e = s;
        while (e < ltrim && *e != ' ' && *e != '\t') ++e;
        std::string id(s, (size_t)(e - s));
        if (id.empty() || !seen.insert(id).second)
          throw std::runtime_error("FASTA identifiers must be unique and nonempty: " + id);
        records.push_back({std::move(id), ""});
        records.back().seq.reserve(256);
      } else {
        if (records.empty()) throw std::runtime_error("sequence before first '>' header");
        auto& seq = records.back().seq;
        for (const char* q = p; q < ltrim; ++q) {
          if (*q == ' ' || *q == '\t') continue;
          seq.push_back((char)normalizeAaChar(*q));
        }
      }
    }
    p = nl ? (nl + 1) : end;
  }
  if (records.empty()) throw std::runtime_error("input FASTA is empty");
  for (const auto& r : records) {
    if (r.seq.empty()) throw std::runtime_error("empty sequence for: " + r.id);
  }
  return records;
}

inline void writeFastaFast(const std::string& output_path,
                           const std::vector<SeqRecord>& records,
                           const std::vector<std::string>& out_seqs,
                           const std::vector<double>& out_th,
                           const std::vector<double>& out_tl,
                           bool confidence_headers) {
  std::string tmp_path = output_path + ".partial";
  FILE* out_f = fopen(tmp_path.c_str(), "wb");
  if (!out_f) throw std::runtime_error("cannot open output file: " + tmp_path);
  std::vector<char> io_buf(4 << 20);
  setvbuf(out_f, io_buf.data(), _IOFBF, io_buf.size());
  for (size_t i = 0; i < records.size(); ++i) {
    if (confidence_headers) {
      fprintf(out_f, ">%s|TH=%.3f|TL=%.3f\n", records[i].id.c_str(), out_th[i], out_tl[i]);
    } else {
      fprintf(out_f, ">%s\n", records[i].id.c_str());
    }
    fwrite(out_seqs[i].data(), 1, out_seqs[i].size(), out_f);
    fputc('\n', out_f);
  }
  if (fclose(out_f) != 0) throw std::runtime_error("failed closing output file");
  if (rename(tmp_path.c_str(), output_path.c_str()) != 0)
    throw std::runtime_error("failed renaming temp output to " + output_path);
}

}  // namespace cutea_common
