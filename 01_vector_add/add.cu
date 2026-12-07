#include <cstdio>
#include <cmath>
#include <vector>

struct Timings {
  float h2dMs;    // host -> device copies
  float kernelMs;
  float d2hMs;    // device -> host copies
};

// define error checking macro that calls the gpuAssert function
#define CUDA_CHECK(ans) { gpuAssert((ans), __FILE__, __LINE__); }

void gpuAssert(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    printf("%s in %s at line %d \n", cudaGetErrorString(err), file, line);
    exit(EXIT_FAILURE);
  }
}

void vecAddHost(float* A_h, float* B_h, float* C_h, int n) {
  for (int i = 0; i < n; ++i) {
    C_h[i] = A_h[i] + B_h[i];
  }

}

__global__
void vecAddKernel(float* A, float* B, float* C, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  // i is a local variable
  // That is, a version of i will be generated for every thread
  // If the grid is launched with 10,000 threads, there will be
  // 10,000 versions of i, one for each thread. 
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}

Timings vecAddStub(float* A_h, float* B_h, float* C_h, int n) {
  Timings t;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  size_t size = n * sizeof(float);
  float *A_d, *B_d, *C_d;

  // Part 1: Allocate device memory for A, B and C
  CUDA_CHECK(cudaMalloc((void**)&A_d, size));
  CUDA_CHECK(cudaMalloc((void**)&B_d, size));
  CUDA_CHECK(cudaMalloc((void**)&C_d, size));

  // Part 2: Copy A and B to device memory and call kernel
  cudaEventRecord(start);
  CUDA_CHECK(cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice));
  cudaEventRecord(stop);

  CUDA_CHECK(cudaEventSynchronize(stop));
  float h2dMs = 0;
  cudaEventElapsedTime(&h2dMs, start, stop);

  const int WARMUP = 5;
  for (int r = 0; r < WARMUP; ++r) {
    vecAddKernel<<<ceil(n/256.0), 256>>>(A_d, B_d, C_d, n);
  }
  CUDA_CHECK(cudaDeviceSynchronize()); // wait until warmup is done

  cudaEventRecord(start);
  vecAddKernel<<<ceil(n/256.0), 256>>>(A_d, B_d, C_d, n);
  CUDA_CHECK(cudaGetLastError());
  cudaEventRecord(stop);

  cudaEventSynchronize(stop);
  float kernelMs = 0;
  cudaEventElapsedTime(&kernelMs, start, stop);

  // Part 3: Copy C from device to memory and free
  cudaEventRecord(start);
  CUDA_CHECK(cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost));
  cudaEventRecord(stop);

  cudaEventSynchronize(stop);
  float d2hMs = 0;
  cudaEventElapsedTime(&d2hMs, start, stop);

  cudaFree(A_d);
  cudaFree(B_d);
  cudaFree(C_d);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  t.h2dMs = h2dMs;
  t.kernelMs = kernelMs;
  t.d2hMs = d2hMs;
  
  return t;
}

int main() {
  int n = 1000003;
  std::vector<float> A_h(n);
  std::vector<float> B_h(n);
  std::vector<float> C_h(n);
  std::vector<float> C_ref(n);

  for (int i = 0; i < n; ++i) {
    A_h[i] = i;
    B_h[i] = i;
  }
  printf("A_h size: %lu\n", A_h.size());
  
  Timings t = vecAddStub(A_h.data(), B_h.data(), C_h.data(), n);
  vecAddHost(A_h.data(), B_h.data(), C_ref.data(), n);

  float maxErr = 0.0f;
  for (int i = 0; i < n; ++i) {
    maxErr = fmaxf(maxErr, fabsf(C_h[i] - C_ref[i]));
  }
  printf("h2dMs: %f\n", t.h2dMs);
  printf("kernelMs: %f\n", t.kernelMs);
  printf("d2hMs: %f\n", t.d2hMs);
  printf("Max error: %f\n", maxErr);

  return 0;
}