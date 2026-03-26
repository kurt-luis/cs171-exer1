#include <iostream>
#include <random>
#include <math.h>
#include <stdlib.h>
#include <cuda_runtime.h>
using namespace std;

template <typename T>
cudaError_t allocateDevice(T** devPtr, size_t size)
{
	return cudaMalloc((void**)devPtr, size);
}

__global__ void kernel_1t1e(float *A, float *B, float *C, int n) 
{
	int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) 
	{
        int index = row * n + col;
        A[index] = B[index] + C[index];
    }
}

__global__ void kernel_1t1r(float *A, float *B, float *C, int n) 
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n) 
	{
        for (int col = 0; col < n; col++) 
		{
            int index = row * n + col;
            A[index] = B[index] + C[index];
        }
    }
}

__global__ void kernel_1t1c(float *A, float *B, float *C, int n) 
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < n) 
	{
        for (int row = 0; row < n; row++) 
		{
            int index = row * n + col;
            A[index] = B[index] + C[index];
        }
    }
}

void queryDevice()
{
    int deviceId;
	
	cudaGetDevice(&deviceId);
	cudaDeviceProp props;
	cudaGetDeviceProperties(&props, deviceId);
	
	cout << "========================DEVICE PROPERTIES=========================\n";
	printf("Device Name: %s\n", props.name);
	printf("Compute Capability: %d.%d\n", props.major, props.minor);
	printf("Total VRAM: %zu GB\n", props.totalGlobalMem / (1024 * 1024 * 1024));
	printf("Warp size: %d\n", props.warpSize);
	printf("SM Count: %d\n", props.multiProcessorCount);
	printf("Max Threads per Block: %d\n", props.maxThreadsPerBlock);
	cout << "==================================================================\n";
}

void randomizeElements(float *mat, int n)
{
	random_device rd;
	mt19937 gen(rd());

	uniform_real_distribution<float> dist(0.0f, 100.0f);

	for (int i = 0; i < n * n; i++)
	{
		mat[i] = dist(gen);
	}
}

void hostMatrixAddition(float *A_h, float*B_h, float*C_h, int n)
{
	float *A_d, *B_d, *C_d;
	size_t size = n * n * sizeof(float);

	allocateDevice(&A_d, size);
    allocateDevice(&B_d, size);
    allocateDevice(&C_d, size);

	cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice);
	cudaMemcpy(C_d, C_h, size, cudaMemcpyHostToDevice);

	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	float totalTime = 0.0f;
	int numRuns = 10;

	for (int i = 0; i < numRuns; i++) {
		cudaEventRecord(start);

		// Option 1: One thread per element
		/*
		dim3 dimBlock_1t1e(16, 16); 
		dim3 dimGrid_1t1e((n + dimBlock_1t1e.x - 1) / dimBlock_1t1e.x, 
						(n + dimBlock_1t1e.y - 1) / dimBlock_1t1e.y);
		kernel_1t1e<<<dimGrid_1t1e, dimBlock_1t1e>>>(A_d, B_d, C_d, n);
		*/

		// Option 2: One thread per row

		/*
		int threadsPerBlock = 256; 
		int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock; 
		kernel_1t1r<<<blocksPerGrid, threadsPerBlock>>>(A_d, B_d, C_d, n);
		*/

		// Option 3: One thread per column
		/*
		int threadsPerBlock = 256; 
		int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock; 
		kernel_1t1c<<<blocksPerGrid, threadsPerBlock>>>(A_d, B_d, C_d, n);
		*/

		cudaEventRecord(stop);
		cudaEventSynchronize(stop);

		float milliseconds = 0;
		cudaEventElapsedTime(&milliseconds, start, stop);
		
		totalTime += milliseconds;
	}

	float avgTime = totalTime / numRuns;
	printf("Average execution time over %d runs: %f ms\n", numRuns, avgTime);

	cudaEventDestroy(start);
	cudaEventDestroy(stop);

	cudaMemcpy(A_h, A_d, size, cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);

}

int main()
{
    queryDevice();

	int N = 4096;

	float *A_h = new float[N * N];
	float *B_h = new float[N * N];
	float *C_h = new float[N * N];

	randomizeElements(B_h, N);
	randomizeElements(C_h, N);

	hostMatrixAddition(A_h, B_h, C_h, N);

	printf("%.2f + %.2f = %.2f\n", B_h[0], C_h[0], A_h[0]);
	printf("%.2f + %.2f = %.2f\n", B_h[1], C_h[1], A_h[1]);
	printf("%.2f + %.2f = %.2f\n", B_h[4097], C_h[4097], A_h[4097]);

	delete[] A_h;
	delete[] B_h;
	delete[] C_h;

	return 0;
}