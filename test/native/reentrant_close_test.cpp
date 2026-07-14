#include "ve_api.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>

namespace {

std::mutex g_mutex;
std::condition_variable g_cv;
void* g_handle = nullptr;
bool g_complete = false;
int g_callback_status = VE_ERR_NATIVE;

void embeddingCallback(int32_t status, intptr_t data_address, int32_t) {
  if (data_address != 0) {
    ve_free(reinterpret_cast<void*>(data_address));
  }

  const int close_status = ve_close(g_handle);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_callback_status = status == VE_OK ? close_status : status;
    g_complete = true;
  }
  g_cv.notify_one();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: reentrant_close_test <model-path>\n");
    return 64;
  }

  int open_status = VE_ERR_NATIVE;
  g_handle = ve_open(argv[1], 256, 2048, 0, 1, 1, &open_status);
  if (g_handle == nullptr || open_status != VE_OK) {
    std::fprintf(stderr, "open failed: %d\n", open_status);
    return 1;
  }

  const std::string text(4096, 'a');
  const int schedule_status =
      ve_embed_async(g_handle, text.c_str(), embeddingCallback);
  if (schedule_status != VE_OK) {
    std::fprintf(stderr, "schedule failed: %d\n", schedule_status);
    ve_close(g_handle);
    return 1;
  }

  std::unique_lock<std::mutex> lock(g_mutex);
  if (!g_cv.wait_for(lock, std::chrono::seconds(30), []() {
        return g_complete;
      })) {
    std::fprintf(stderr, "callback timed out\n");
    return 1;
  }
  const int callback_status = g_callback_status;
  lock.unlock();

  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  if (callback_status != VE_OK) {
    std::fprintf(stderr, "callback failed: %d\n", callback_status);
    return 1;
  }
  return 0;
}
