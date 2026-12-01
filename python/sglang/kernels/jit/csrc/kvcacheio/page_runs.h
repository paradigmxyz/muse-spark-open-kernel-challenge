#pragma once

#include <cstdint>

namespace sglang {

// Host-side bookkeeping for staged write-back: the staging buffer holds pages
// 0..num_pages-1 back to back, and page p goes to destination token row
// dst_indices[p * page_size]. Consecutive staging pages whose destination rows
// are also consecutive form one contiguous span on both sides, so they can be
// moved with a single copy. Calls fn(first_page, run_pages, dst_row) for each
// maximal run, in page order, and returns the number of runs.
//
// Every page lands in the same bytes as with one copy per page, and the runs
// are issued in page order, so even repeated destinations resolve the same way.
template <typename Fn>
inline int64_t
for_each_contiguous_page_run(const int64_t* dst_indices, const int64_t num_pages, const int64_t page_size, Fn&& fn) {
  int64_t num_runs = 0;
  int64_t begin = 0;
  while (begin < num_pages) {
    const int64_t dst_row = dst_indices[begin * page_size];
    int64_t end = begin + 1;
    while (end < num_pages && dst_indices[end * page_size] == dst_row + (end - begin) * page_size) {
      ++end;
    }
    fn(begin, end - begin, dst_row);
    ++num_runs;
    begin = end;
  }
  return num_runs;
}

}  // namespace sglang
