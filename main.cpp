#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include "shader.h"
#include "shader_code.h"
#include <vector>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include "perlin.cpp"
#include "kernel.h"
#include "cuda_gl_interop.h"

int SCR_W = 800;
int SCR_H = 800;

// Callback for resizing viewport when window is resized
void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
    SCR_W = width;
    SCR_H = height;
    glViewport(0, 0, width, height);
}

float simpleNoise2D(int x, int y)
{
    int n = x + y * 257;
    n = (n << 13) ^ n;
    return (1.0 - ((n * (n * n * 15731 + 789221) + 1376312589) &
        0x7fffffff) / 1073741824.0);
}

glm::vec3 cameraPos = glm::vec3(0.0f, 3.0f, 3.0f);
glm::vec3 cameraFront = glm::vec3(0.0f, 0.0f, -1.0f);
glm::vec3 cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);
glm::vec3 lightPos = glm::vec3(0.0f, 7.0f, 0.0f);
glm::vec3 lightColor = glm::vec3(.5f);

std::vector<Vertex> vertices;
std::vector<unsigned int> indices;
int indices_count = 0;

unsigned int quadVAO, quadVBO, quadEBO;

void generateQuadBuffers(int rows, int cols, float width, float depth) {
    indices_count = 0;

    glGenVertexArrays(1, &quadVAO);
    glGenBuffers(1, &quadVBO);
    glGenBuffers(1, &quadEBO);

    glBindVertexArray(quadVAO);

    glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
    glBufferData(GL_ARRAY_BUFFER, rows*cols*sizeof(Vertex), nullptr, GL_DYNAMIC_DRAW);

    // Indices
    for (int i = 0; i < rows - 1; i++) {
        for (int j = 0; j < cols - 1; j++) {
            int v0 = i * cols + j;
            int v1 = v0 + 1;
            int v2 = v0 + cols;
            int v3 = v2 + 1;

            indices.push_back(v0);
            indices.push_back(v2);
            indices.push_back(v1);

            indices.push_back(v1);
            indices.push_back(v2);
            indices.push_back(v3);

            indices_count += 6;
        }
    }

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, quadEBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(unsigned int) * indices.size(), indices.data(), GL_STATIC_DRAW);


    cudaGraphicsResource* cudaVBO;
    cudaGraphicsResource* cudaEBO;

    cudaGraphicsGLRegisterBuffer(&cudaVBO, quadVBO, cudaGraphicsRegisterFlagsWriteDiscard);
    cudaGraphicsGLRegisterBuffer(&cudaEBO, quadEBO, cudaGraphicsRegisterFlagsWriteDiscard);

    cudaGraphicsMapResources(1, &cudaVBO, 0);
    cudaGraphicsMapResources(1, &cudaEBO, 0);

    Vertex* d_vbo_ptr;
    size_t size_vbo;

    unsigned int* d_ebo_ptr;
    size_t size_ebo;

    cudaGraphicsResourceGetMappedPointer((void**)&d_vbo_ptr, &size_vbo, cudaVBO);
    cudaGraphicsResourceGetMappedPointer((void**)&d_ebo_ptr, &size_ebo, cudaEBO);

    callGenVertices(rows, cols, width, depth, d_vbo_ptr);
    generateNormals(d_vbo_ptr, d_ebo_ptr, indices_count / 3);
    
    cudaGraphicsUnmapResources(1, &cudaVBO, 0);
    cudaGraphicsUnmapResources(1, &cudaEBO, 0);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, pos));
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, normal));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, tex));
    glEnableVertexAttribArray(2);

    glBindVertexArray(0);
}

unsigned int grassTex;

void loadTexture(unsigned int glWrap = GL_REPEAT) {
    int w, h, c;
    unsigned char* texture = stbi_load("grass.png", &w, &h, &c, 4);
    if (!texture) return;
    glGenTextures(1, &grassTex);
    glBindTexture(GL_TEXTURE_2D, grassTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, texture);
    stbi_image_free(texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, glWrap);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, glWrap);
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
}

float yaw = 0.0f; // facing -Z
float pitch = 0.0f;
float lastX = 400, lastY = 300;
bool firstMouse = true;
float cameraY = 3.0f;

float deltaTime = 0.0f;
float lastFrame = 0.0f;

// Mouse callback
void mouse_callback(GLFWwindow* window, double xpos, double ypos) {
    if (firstMouse) { lastX = xpos; lastY = ypos; firstMouse = false; }

    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos; // reversed
    lastX = xpos; lastY = ypos;

    float sensitivity = 0.1f;
    xoffset *= sensitivity;
    yoffset *= sensitivity;

    yaw += xoffset;
    pitch += yoffset;

    if (pitch > 89.0f) pitch = 89.0f;
    if (pitch < -89.0f) pitch = -89.0f;

    glm::vec3 front;
    front.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
    front.y = sin(glm::radians(pitch));
    front.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
    cameraFront = glm::normalize(front);
}

// Keyboard input
void processInput(GLFWwindow* window) {
    float currentFrame = glfwGetTime();
    deltaTime = currentFrame - lastFrame;
    lastFrame = currentFrame;
    float cameraSpeed = 2.5f * deltaTime;

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        cameraPos += cameraSpeed * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        cameraPos -= cameraSpeed * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        cameraPos -= glm::normalize(glm::cross(cameraFront, cameraUp)) * cameraSpeed;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        cameraPos += glm::normalize(glm::cross(cameraFront, cameraUp)) * cameraSpeed;

    if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
        cameraY += deltaTime * 1.5f;
    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS)
        cameraY -= deltaTime * 1.5f;
}

int main() {
    // Init GLFW
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return -1;
    }

    // Set up OpenGL context version (Core profile)
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    // Create window
    GLFWwindow* window = glfwCreateWindow(800, 600, "OpenGL Template", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);

    // Load GLAD to get OpenGL function pointers
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD\n";
        return -1;
    }

    initCudaPerlin();
    generateQuadBuffers(500, 500, 16, 16);

    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    Shader phongShader(phongVertex, phongFragment);

    glEnable(GL_DEPTH_TEST);

    /*loadTexture();*/

    // Main loop
    while (!glfwWindowShouldClose(window)) {
        // Input
        processInput(window);

        // Rendering
        glClearColor(0.1f, 0.1f, 0.15f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        phongShader.use();

        /*glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, grassTex);*/

        glm::mat4 model = glm::mat4(1.0f);
        cameraPos.y = cameraY;
        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + cameraFront, cameraUp);
        glm::mat4 projection = glm::perspective(glm::radians(45.0f), (float)SCR_W / (float)SCR_H, 0.1f, 100.0f);

        phongShader.setMat4("model", model);
        phongShader.setMat4("view", view);
        phongShader.setMat4("projection", projection);
        phongShader.setVec3("viewPos", cameraPos);
        phongShader.setVec3("lightPos", lightPos);
        phongShader.setVec3("lightColor", lightColor);
        phongShader.setInt("tex", 0);

        glBindVertexArray(quadVAO);
        glDrawElements(GL_TRIANGLES, indices_count, GL_UNSIGNED_INT, 0);

        // Swap buffers and poll events
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}