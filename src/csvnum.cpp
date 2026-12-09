// csvnum - batch CSV numeric-column converter.
//
// Conversion semantics (compatible with Python's float()/repr by value):
//   - ASCII whitespace around a field is ignored.
//   - Empty field            -> empty output (or "nan" with --empty=nan).
//   - nan / inf / infinity (any case, optional sign) -> NaN / +/-Inf.
//   - Decimal overflow  (e.g. 1e400)  -> +/-inf   (like float("1e400")).
//   - Decimal underflow (e.g. 1e-400) -> +/-0.0, sign preserved.
//   - Subnormals are parsed exactly.
//   - Anything unparseable -> original bytes passed through
//     (or "nan" with --invalid=nan).
//   - Numbers are re-emitted in shortest round-trip form (std::to_chars);
//     NaN -> "nan", +/-Inf -> "inf" / "-inf".
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

struct Options {
  char delim = ',';
  bool convert_all = true;
  std::vector<uint8_t> columns;  // 1-based bitmap when !convert_all
  bool header = false;
  bool empty_nan = false;
  bool invalid_nan = false;
  const char* input_path = nullptr;
  const char* output_path = nullptr;
  int workers = 0;  // 0 -> auto
};

bool column_selected(const Options& opt, size_t col1) {
  if (opt.convert_all) return true;
  return col1 >= 1 && col1 <= opt.columns.size() && opt.columns[col1 - 1];
}

// ---------------------------------------------------------------------------
// Scalar conversion
// ---------------------------------------------------------------------------

void trim_field(const char*& b, const char*& e) {
  while (b < e && (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n' ||
                   *b == '\f' || *b == '\v'))
    ++b;
  while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' ||
                   e[-1] == '\n' || e[-1] == '\f' || e[-1] == '\v'))
    --e;
}

bool ieq(const char* b, const char* e, const char* word) {
  size_t n = std::strlen(word);
  if (static_cast<size_t>(e - b) != n) return false;
  for (size_t i = 0; i < n; ++i)
    if ((b[i] | 0x20) != word[i]) return false;
  return true;
}

void append_double(std::string& out, double v) {
  if (std::isnan(v)) {
    out += "nan";
    return;
  }
  if (std::isinf(v)) {
    out += std::signbit(v) ? "-inf" : "inf";
    return;
  }
  char buf[32];
  auto r = std::to_chars(buf, buf + sizeof(buf), v);
  out.append(buf, r.ptr);
}

// Fallback for the rare out-of-range case: strtod yields +/-HUGE_VAL on
// overflow and +/-0 or a subnormal on underflow, matching Python float().
double parse_out_of_range(const char* b, const char* e) {
  char tmp[64];
  size_t n = static_cast<size_t>(e - b);
  if (n >= sizeof(tmp)) n = sizeof(tmp) - 1;
  std::memcpy(tmp, b, n);
  tmp[n] = '\0';
  return std::strtod(tmp, nullptr);
}

// Converts one field (already unquoted) into `out`.
// Returns false only for invalid passthrough, in which case nothing is
// appended and the caller must emit the original bytes.
bool convert_field(std::string& out, const char* fb, const char* fe,
                   const Options& opt) {
  trim_field(fb, fe);
  if (fb == fe) {
    if (opt.empty_nan) out += "nan";
    return true;
  }

  const char* p = fb;
  bool neg = false;
  if (*p == '+' || *p == '-') {
    neg = (*p == '-');
    ++p;
    // A second sign (e.g. "--1") is invalid for Python float().
    if (p == fe || *p == '+' || *p == '-') {
      if (opt.invalid_nan) {
        out += "nan";
        return true;
      }
      return false;
    }
  }

  // Special values: nan / inf / infinity (case-insensitive).
  if (ieq(p, fe, "nan")) {
    out += "nan";
    return true;
  }
  if (ieq(p, fe, "inf") || ieq(p, fe, "infinity")) {
    out += neg ? "-inf" : "inf";
    return true;
  }

  // Python float() allows single underscores between digits ("1_000").
  // Handle them in a slow path so the hot path stays allocation-free.
  if (std::find(p, fe, '_') != fe) {
    size_t n = static_cast<size_t>(fe - p);
    if (n < 128) {
      char tmp[128];
      size_t m = 0;
      bool ok = true;
      for (size_t i = 0; i < n && ok; ++i) {
        if (p[i] == '_') {
          if (i == 0 || i + 1 >= n || !isdigit((unsigned char)p[i - 1]) ||
              !isdigit((unsigned char)p[i + 1]))
            ok = false;
        } else {
          tmp[m++] = p[i];
        }
      }
      if (ok) {
        double uv = 0.0;
        auto ur = std::from_chars(tmp, tmp + m, uv);
        if (ur.ec == std::errc::result_out_of_range && ur.ptr == tmp + m) {
          uv = parse_out_of_range(tmp, tmp + m);
          append_double(out, neg ? -uv : uv);
          return true;
        }
        if (ur.ec == std::errc{} && ur.ptr == tmp + m) {
          append_double(out, neg ? -uv : uv);
          return true;
        }
      }
    }
    if (opt.invalid_nan) {
      out += "nan";
      return true;
    }
    return false;
  }

  // from_chars in glibc also accepts "nan(...)"/"inf" words; restrict the
  // fast path to fields starting with a digit or '.' to match Python.
  if (!(*p >= '0' && *p <= '9') && *p != '.') {
    if (opt.invalid_nan) {
      out += "nan";
      return true;
    }
    return false;
  }

  double v = 0.0;
  auto r = std::from_chars(p, fe, v);
  if (r.ec == std::errc::result_out_of_range) {
    v = parse_out_of_range(p, fe);
    append_double(out, neg ? -v : v);
    return true;
  }
  if (r.ec == std::errc{} && r.ptr == fe) {
    append_double(out, neg ? -v : v);
    return true;
  }
  // Leading '.' (e.g. ".5") is rejected by some from_chars builds but is
  // valid for Python float(); retry through strtod for that shape only.
  if (*p == '.' && p + 1 < fe) {
    size_t n = static_cast<size_t>(fe - p);
    if (n < 64) {
      char tmp[64];
      std::memcpy(tmp, p, n);
      tmp[n] = '\0';
      char* end = nullptr;
      v = std::strtod(tmp, &end);
      if (end == tmp + n) {
        append_double(out, neg ? -v : v);
        return true;
      }
    }
  }
  if (opt.invalid_nan) {
    out += "nan";
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Line processing (quote-aware CSV field splitting)
// ---------------------------------------------------------------------------

// Processes one line (terminator excluded) and appends the converted line
// plus its original terminator to `out`.
void process_line(std::string& out, const char* lb, const char* le,
                  const char* term, size_t term_len, const Options& opt) {
  const char* p = lb;
  size_t col = 1;
  while (true) {
    const char* fb = p;
    const char* fe = p;
    bool quoted = (p < le && *p == '"');
    if (quoted) {
      // Find the closing quote; "" is an escaped quote.
      const char* q = p + 1;
      while (q < le) {
        if (*q == '"') {
          if (q + 1 < le && q[1] == '"') {
            q += 2;
            continue;
          }
          break;
        }
        ++q;
      }
      // Unquoted content is [p+1, q); field ends after the closing quote.
      fb = p + 1;
      fe = q;
      p = (q < le) ? q + 1 : le;
      if (column_selected(opt, col)) {
        // Unescape "" -> " into a scratch buffer only when needed.
        bool ok;
        if (std::find(fb, fe, '"') == fe) {
          ok = convert_field(out, fb, fe, opt);
        } else {
          std::string tmp;
          tmp.reserve(static_cast<size_t>(fe - fb));
          for (const char* s = fb; s < fe; ++s) {
            if (*s == '"' && s + 1 < fe && s[1] == '"') {
              tmp += '"';
              ++s;
            } else {
              tmp += *s;
            }
          }
          ok = convert_field(out, tmp.data(), tmp.data() + tmp.size(), opt);
        }
        if (!ok) out.append(fb - 1, p);  // keep original quoted bytes
      } else {
        out.append(fb - 1, p);  // original quoted field verbatim
      }
    } else {
      const char* q = p;
      while (q < le && *q != opt.delim) ++q;
      fb = p;
      fe = q;
      p = q;
      if (column_selected(opt, col)) {
        if (!convert_field(out, fb, fe, opt)) out.append(fb, fe);
      } else {
        out.append(fb, fe);
      }
    }
    if (p < le && *p == opt.delim) {
      out += opt.delim;
      ++p;
      ++col;
      continue;
    }
    break;
  }
  out.append(term, term_len);
}

// ---------------------------------------------------------------------------
// Pipeline: reader -> workers -> writer, bounded queues keep RSS low.
// ---------------------------------------------------------------------------

struct Batch {
  uint64_t seq = 0;
  std::string data;                // raw bytes; lines keep their terminators
  std::vector<uint32_t> line_off;  // offset of each line start
  std::vector<uint32_t> line_len;  // length including terminator
};

template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t cap) : cap_(cap) {}

  bool push(T item) {
    std::unique_lock<std::mutex> lk(mu_);
    not_full_.wait(lk, [&] { return q_.size() < cap_ || closed_; });
    if (closed_) return false;
    q_.push_back(std::move(item));
    not_empty_.notify_one();
    return true;
  }

  bool pop(T& item) {
    std::unique_lock<std::mutex> lk(mu_);
    not_empty_.wait(lk, [&] { return !q_.empty() || closed_; });
    if (q_.empty()) return false;
    item = std::move(q_.front());
    q_.pop_front();
    not_full_.notify_one();
    return true;
  }

  void close() {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    not_empty_.notify_all();
    not_full_.notify_all();
  }

 private:
  size_t cap_;
  std::deque<T> q_;
  std::mutex mu_;
  std::condition_variable not_empty_;
  std::condition_variable not_full_;
  bool closed_ = false;
};

// Reader: fills batches of ~kBatchBytes of raw input, splitting only at
// quote-aware line boundaries so workers never see partial lines.
void reader_thread(int fd, BoundedQueue<Batch*>* in_q,
                   BoundedQueue<Batch*>* free_q, size_t batch_bytes) {
  uint64_t seq = 0;
  Batch* cur = nullptr;
  if (!free_q->pop(cur)) return;
  cur->seq = seq;
  cur->data.clear();
  cur->line_off.clear();
  cur->line_len.clear();

  char buf[1 << 16];
  size_t line_start = 0;
  bool in_quotes = false;
  bool done = false;
  while (!done) {
    ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n <= 0) done = true;
    size_t chunk = (n > 0) ? static_cast<size_t>(n) : 0;
    size_t consumed = 0;
    while (consumed < chunk) {
      // Append the whole read chunk, then index any newlines in it.
      size_t base = cur->data.size();
      cur->data.append(buf + consumed, chunk - consumed);
      consumed = chunk;
      for (size_t i = base; i < cur->data.size(); ++i) {
        char c = cur->data[i];
        if (c == '"') {
          // Toggle quote state; "" inside quotes toggles twice -> no-op.
          if (in_quotes && i + 1 < cur->data.size() &&
              cur->data[i + 1] == '"') {
            ++i;
            continue;
          }
          in_quotes = !in_quotes;
        } else if (c == '\n' && !in_quotes) {
          cur->line_off.push_back(static_cast<uint32_t>(line_start));
          cur->line_len.push_back(static_cast<uint32_t>(i + 1 - line_start));
          line_start = i + 1;
        }
      }
      // Ship the batch once its complete lines reach batch_bytes; the
      // trailing partial line is carried into the next batch.
      if (line_start >= batch_bytes) {
        std::string tail(cur->data.data() + line_start,
                         cur->data.size() - line_start);
        cur->data.resize(line_start);
        in_q->push(cur);
        ++seq;
        if (!free_q->pop(cur)) return;
        cur->seq = seq;
        cur->data.clear();  // keeps the reserved capacity
        cur->data.append(tail);
        cur->line_off.clear();
        cur->line_len.clear();
        line_start = 0;
        in_quotes = false;
      }
    }
  }
  // Flush the trailing partial line (file not ending with newline).
  if (line_start < cur->data.size()) {
    cur->line_off.push_back(static_cast<uint32_t>(line_start));
    cur->line_len.push_back(
        static_cast<uint32_t>(cur->data.size() - line_start));
  }
  if (!cur->line_off.empty()) in_q->push(cur);
  in_q->close();
}

struct WorkerCtx {
  const Options* opt;
  BoundedQueue<Batch*>* in_q;
  BoundedQueue<Batch*>* out_q;
  BoundedQueue<Batch*>* free_q;
};

void worker_thread(WorkerCtx ctx) {
  Batch* b = nullptr;
  std::string out;  // reused across batches to avoid big-alloc churn
  while (ctx.in_q->pop(b)) {
    out.clear();
    out.reserve(b->data.size() + b->data.size() / 4);
    size_t idx = 0;
    for (size_t i = 0; i < b->line_off.size(); ++i, ++idx) {
      const char* lb = b->data.data() + b->line_off[i];
      const char* le = lb + b->line_len[i];
      const char* term = "\n";
      size_t term_len = 0;
      if (b->line_len[i] > 0 && le[-1] == '\n') {
        term = le - 1;
        term_len = 1;
        --le;
        if (le > lb && le[-1] == '\r') {  // preserve CRLF
          term = le - 1;
          term_len = 2;
          --le;
        }
      }
      if (ctx.opt->header && b->seq == 0 && idx == 0) {
        out.append(lb, le);
        out.append(term, term_len);
        continue;
      }
      process_line(out, lb, le, term, term_len, *ctx.opt);
    }
    b->data.swap(out);  // reuse the allocation for the output bytes
    b->line_off.clear();
    b->line_len.clear();
    ctx.out_q->push(b);
  }
}

void writer_thread(int fd, BoundedQueue<Batch*>* out_q,
                   BoundedQueue<Batch*>* free_q, uint64_t /*unused*/) {
  uint64_t next = 0;
  std::map<uint64_t, Batch*> pending;
  Batch* b = nullptr;
  bool open = true;
  while (open || !pending.empty()) {
    if (open) {
      if (out_q->pop(b)) {
        pending.emplace(b->seq, b);
      } else {
        open = false;
      }
    }
    auto it = pending.find(next);
    while (it != pending.end()) {
      Batch* ready = it->second;
      pending.erase(it);
      const char* p = ready->data.data();
      size_t left = ready->data.size();
      while (left > 0) {
        ssize_t w = ::write(fd, p, left);
        if (w <= 0) {
          left = 0;
          break;
        }
        p += w;
        left -= static_cast<size_t>(w);
      }
      ready->data.clear();
      free_q->push(ready);
      ++next;
      it = pending.find(next);
    }
  }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

void usage(const char* argv0) {
  std::fprintf(
      stderr,
      "usage: %s [options] <input.csv> <output.csv>\n"
      "  -c COLS     1-based column list, e.g. -c 2,3,5 (default: all)\n"
      "  -d DELIM    field delimiter (default: ',')\n"
      "  --header    pass the first line through unchanged\n"
      "  --empty=nan     emit nan for empty fields (default: keep empty)\n"
      "  --invalid=nan   emit nan for unparseable fields (default: keep)\n"
      "  -j N        worker threads (default: auto)\n"
      "  '-' as input/output means stdin/stdout.\n",
      argv0);
}

bool parse_columns(const char* s, Options& opt) {
  opt.convert_all = false;
  int max_col = 0;
  std::vector<int> cols;
  const char* p = s;
  while (*p) {
    char* end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p || v < 1 || v > 1 << 20) return false;
    cols.push_back(static_cast<int>(v));
    max_col = std::max(max_col, static_cast<int>(v));
    p = (*end == ',') ? end + 1 : end;
    if (*end && *end != ',') return false;
    if (!*p) break;
  }
  opt.columns.assign(static_cast<size_t>(max_col), 0);
  for (int c : cols) opt.columns[static_cast<size_t>(c) - 1] = 1;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (!std::strcmp(a, "-c") && i + 1 < argc) {
      if (!parse_columns(argv[++i], opt)) {
        std::fprintf(stderr, "invalid column list\n");
        return 2;
      }
    } else if (!std::strcmp(a, "-d") && i + 1 < argc) {
      opt.delim = argv[++i][0];
    } else if (!std::strcmp(a, "--header")) {
      opt.header = true;
    } else if (!std::strcmp(a, "--empty=nan")) {
      opt.empty_nan = true;
    } else if (!std::strcmp(a, "--invalid=nan")) {
      opt.invalid_nan = true;
    } else if (!std::strcmp(a, "-j") && i + 1 < argc) {
      opt.workers = std::atoi(argv[++i]);
    } else if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) {
      usage(argv[0]);
      return 0;
    } else {
      pos.push_back(a);
    }
  }
  if (pos.size() != 2) {
    usage(argv[0]);
    return 2;
  }
  opt.input_path = pos[0];
  opt.output_path = pos[1];

  int in_fd = STDIN_FILENO;
  if (std::strcmp(opt.input_path, "-")) {
    in_fd = ::open(opt.input_path, O_RDONLY);
    if (in_fd < 0) {
      std::perror(opt.input_path);
      return 1;
    }
  }
  int out_fd = STDOUT_FILENO;
  if (std::strcmp(opt.output_path, "-")) {
    out_fd = ::open(opt.output_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
      std::perror(opt.output_path);
      return 1;
    }
  }

  int workers = opt.workers;
  if (workers <= 0) {
    unsigned hw = std::thread::hardware_concurrency();
    workers = static_cast<int>(hw > 2 ? hw - 2 : 1);
    if (workers > 8) workers = 8;
  }

  // Bounded in-flight batches keep peak RSS far below the input size.
  const size_t kBatchBytes = 2u << 20;          // 2 MiB of raw input
  const size_t kInFlight = static_cast<size_t>(workers) + 4;

  BoundedQueue<Batch*> in_q(kInFlight);
  BoundedQueue<Batch*> out_q(kInFlight);
  BoundedQueue<Batch*> free_q(kInFlight + 1);
  for (size_t i = 0; i < kInFlight; ++i) {
    Batch* b = new Batch();
    b->data.reserve(kBatchBytes + (1 << 16));
    free_q.push(b);
  }

  std::thread reader(reader_thread, in_fd, &in_q, &free_q, kBatchBytes);
  std::vector<std::thread> pool;
  WorkerCtx ctx{&opt, &in_q, &out_q, &free_q};
  for (int i = 0; i < workers; ++i) pool.emplace_back(worker_thread, ctx);
  std::thread writer(writer_thread, out_fd, &out_q, &free_q, 0);

  reader.join();
  for (auto& t : pool) t.join();
  out_q.close();
  writer.join();

  if (in_fd != STDIN_FILENO) ::close(in_fd);
  if (out_fd != STDOUT_FILENO) ::close(out_fd);
  return 0;
}
