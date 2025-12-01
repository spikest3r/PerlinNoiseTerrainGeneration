#pragma once
struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 tex;
};

void initCudaPerlin();
void terminateCudaPerlin();
void callGenVertices(int rows, int cols, int width, int depth, Vertex* dptr);
void generateNormals(Vertex* vertices, unsigned int* indices, int triCount);