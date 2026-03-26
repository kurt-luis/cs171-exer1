#include <iostream>
#include <random>
#include <math.h>
#include <stdlib.h>
#include <cuda_runtime.h>
using namespace std;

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

int main()
{
    queryDevice();

    int N = 4096;

	float *A_h = new float[N * N];
	float *B_h = new float[N * N];
	float *C_h = new float[N * N];

	randomizeElements(B_h, N);
	randomizeElements(C_h, N);

	return 0;
}