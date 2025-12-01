
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <cmath>
#include <vector>
#include <iostream>
#include <random>
#include <glm/glm.hpp>
#include "kernel.h"

__constant__ int perm[512];

Vertex* vertices_d;

__device__ float fade(float t) {
	return t * t * t * (t * (t * 6 - 15) + 10);
}

__device__ float lerp(float t, float a, float b) {
	return a + t * (b - a);
}

__device__ float grad(int hash, float x, float y) {
	int h = hash & 7; // 8 directions
	float u = h < 4 ? x : y;
	float v = h < 4 ? y : x;
	return ((h & 1) ? -u : u) + ((h & 2) ? -2.0f * v : 2.0f * v);
}

__device__ float perlinNoise(float x, float y) {
    int X = (int)floor(x) & 255;
    int Y = (int)floor(y) & 255;

    // Relative x, y in cell
    x -= floor(x);
    y -= floor(y);

    // Compute fade curves for x, y
    float u = fade(x);
    float v = fade(y);

    // Hash coordinates of the corners
    int aa = perm[(perm[X & 255] + (Y & 255)) & 255];
    int ab = perm[(perm[X & 255] + ((Y + 1) & 255)) & 255];
    int ba = perm[(perm[(X + 1) & 255] + (Y & 255)) & 255];
    int bb = perm[(perm[(X + 1) & 255] + ((Y + 1) & 255)) & 255];

    // Add blended results from corners
    float res = lerp(v,
        lerp(u, grad(aa, x, y), grad(ba, x - 1, y)),
        lerp(u, grad(ab, x, y - 1), grad(bb, x - 1, y - 1))
    );
    
    return (res + 1.0f) / 2.0f;
}

__device__ float fastPow(float x, float y) {
    return __expf(y * __logf(x));
}

__global__ void genVertices(int width, int depth, int rows, int cols, Vertex* vertices) {
    int t_x = blockIdx.x * blockDim.x + threadIdx.x;
    int t_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (t_x >= cols || t_y >= rows) return;

    int idx = t_y * cols + t_x;

    float x = -width / 2.0f + (float)t_x * ((float)width / (cols - 1));
    float y = 0.0f;
    float z = -depth / 2.0f + (float)t_y * ((float)depth / (rows - 1));

    float u = (float)t_x / (cols - 1);
    float v = (float)t_y / (rows - 1);

    float nx = t_x / float(cols);
    float ny = t_y / float(rows);

    constexpr float domainScale = 2.0f; // Controls the "zoom" level
    nx *= domainScale;
    ny *= domainScale;

    float e = 0;
    float amplitude = 1.0;
    float frequency = 1.0;

    constexpr float persistence = 0.5;
    constexpr float lacunarity = 3.0;
    
    float totalAmplitude = 0.0f;

    for (int z = 0; z < 5; z++) { // 5 octaves
        e += amplitude * perlinNoise(frequency * nx, frequency * ny);
        totalAmplitude += amplitude;
        amplitude *= persistence;
        frequency *= lacunarity;
    }

    float val = max(e / totalAmplitude, 1e-6f);
    constexpr float heightScale = 5.f; // or whatever looks good
    float finalValue = fastPow(val, 4.5f) * heightScale;

    vertices[idx] = {
        glm::vec3(x,finalValue,z),
        glm::vec3(0.0f, 1.0f, 0.0f),
        glm::vec2(u, v),
    };
}

void initCudaPerlin() {
    int h_perm[512];
    // generate gradients/permutation on CPU
    for (int i = 0; i < 256; i++) h_perm[i] = i;
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(h_perm, h_perm + 256, g);
    // duplicate for overflow
    for (int i = 0; i < 256; i++) h_perm[i + 256] = h_perm[i];

    cudaMemcpyToSymbol(perm, h_perm, sizeof(h_perm));
}

void terminateCudaPerlin() {
    
}

void callGenVertices(int rows, int cols, int width, int depth, Vertex* dptr) {
    dim3 block(16, 16);
    dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    genVertices << <grid, block >> > (width, depth, rows, cols, dptr);
    cudaDeviceSynchronize();
}

__global__ void computeTriangleNormals(Vertex* vertices, const unsigned int* indices, int triCount)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= triCount) return;

    // Each thread handles one triangle
    unsigned int idx0 = indices[i * 3 + 0];
    unsigned int idx1 = indices[i * 3 + 1];
    unsigned int idx2 = indices[i * 3 + 2];

    glm::vec3 v0 = vertices[idx0].pos;
    glm::vec3 v1 = vertices[idx1].pos;
    glm::vec3 v2 = vertices[idx2].pos;

    // Edge vectors
    glm::vec3 e1 = v1 - v0;
    glm::vec3 e2 = v2 - v0;

    // Cross product = triangle normal
    glm::vec3 n = glm::cross(e1, e2);

    // Normalize branch-free using rsqrtf
    float len = rsqrtf(n.x * n.x + n.y * n.y + n.z * n.z + 1e-8f);
    n *= len;

    // Assign same normal to all triangle vertices
    vertices[idx0].normal = n;
    vertices[idx1].normal = n;
    vertices[idx2].normal = n;
}

void generateNormals(Vertex* vertices, unsigned int* indices, int triCount) {
    int threadsPerBlock = 128;
    int blocks = (triCount + threadsPerBlock - 1) / threadsPerBlock;
    computeTriangleNormals << <blocks, threadsPerBlock >> > (vertices, indices, triCount);
    cudaDeviceSynchronize();
}