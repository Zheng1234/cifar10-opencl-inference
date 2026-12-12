#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

constexpr size_t INPUT_SIZE = 3 * 32 * 32;
constexpr size_t CONV1_SIZE = 32 * 32 * 32;
constexpr size_t POOL1_SIZE = 32 * 16 * 16;
constexpr size_t CONV2_SIZE = 64 * 16 * 16;
constexpr size_t POOL2_SIZE = 64 * 8 * 8;
constexpr size_t FC1_SIZE = 128;
constexpr size_t FC2_SIZE = 10;

const char *classNames[] = {"airplane", "automobile", "bird",  "cat",  "deer",
                            "dog",      "frog",       "horse", "ship", "truck"};

std::vector<float> loadBinary(const std::string &filename, size_t count) {
  std::vector<float> data(count);
  std::ifstream file(filename, std::ios::binary);

  if (!file) {
    std::cerr << "Cannot open " << filename << '\n';
    std::exit(1);
  }

  file.read(reinterpret_cast<char *>(data.data()), count * sizeof(float));

  if (!file ||
      file.gcount() != static_cast<std::streamsize>(count * sizeof(float))) {
    std::cerr << "Invalid data size in " << filename << '\n';
    std::exit(1);
  }

  return data;
}

std::string loadText(const std::string &filename) {
  std::ifstream file(filename);

  if (!file) {
    std::cerr << "Cannot open " << filename << '\n';
    std::exit(1);
  }

  return std::string(std::istreambuf_iterator<char>(file),
                     std::istreambuf_iterator<char>());
}

void checkCL(cl_int err, const char *operation) {
  if (err != CL_SUCCESS) {
    std::cerr << operation << " failed: " << err << '\n';
    std::exit(1);
  }
}

int main(int argc, char *argv[]) {
  // Load input image.
  // Select input image from command line.
  const std::string inputFile = (argc > 1) ? argv[1] : "input.bin";

  auto input = loadBinary(inputFile, INPUT_SIZE);

  std::cout << "Input image: " << inputFile << '\n';

  // Load all trained model parameters.
  auto conv1Weights =
      loadBinary("onnx_weights/conv1.weight.bin", 32 * 3 * 3 * 3);
  auto conv1Bias = loadBinary("onnx_weights/conv1.bias.bin", 32);

  auto conv2Weights =
      loadBinary("onnx_weights/conv2.weight.bin", 64 * 32 * 3 * 3);
  auto conv2Bias = loadBinary("onnx_weights/conv2.bias.bin", 64);

  auto fc1Weights = loadBinary("onnx_weights/fc1.weight.bin", 128 * 4096);
  auto fc1Bias = loadBinary("onnx_weights/fc1.bias.bin", 128);

  auto fc2Weights = loadBinary("onnx_weights/fc2.weight.bin", 10 * 128);
  auto fc2Bias = loadBinary("onnx_weights/fc2.bias.bin", 10);

  std::cout << "Model parameters loaded.\n";

  // Select the requested OpenCL device.
  const std::string deviceArg = (argc > 2) ? argv[2] : "gpu";

  cl_device_type requestedType;

  if (deviceArg == "gpu")
    requestedType = CL_DEVICE_TYPE_GPU;
  else if (deviceArg == "cpu")
    requestedType = CL_DEVICE_TYPE_CPU;
  else {
    std::cerr << "Usage: " << argv[0] << " [input.bin] [gpu|cpu]\n";
    return 1;
  }
const std::string deviceLabel =
    (requestedType == CL_DEVICE_TYPE_GPU) ? "GPU" : "CPU";
  cl_uint numPlatforms = 0;
  checkCL(clGetPlatformIDs(0, nullptr, &numPlatforms), "clGetPlatformIDs");

  if (numPlatforms == 0) {
    std::cerr << "No OpenCL platforms found.\n";
    return 1;
  }

  std::vector<cl_platform_id> platforms(numPlatforms);

  checkCL(clGetPlatformIDs(numPlatforms, platforms.data(), nullptr),
          "clGetPlatformIDs");

  cl_platform_id platform = nullptr;
  cl_device_id device = nullptr;

  for (auto p : platforms) {
    cl_device_id candidate = nullptr;

    cl_int status = clGetDeviceIDs(p, requestedType, 1, &candidate, nullptr);

    if (status == CL_SUCCESS) {
      platform = p;
      device = candidate;
      break;
    }
  }

  if (!device) {
    std::cerr << "No OpenCL " << deviceArg << " device found.\n";
    return 1;
  }

  char platformName[256] = {};
  char deviceName[256] = {};

  checkCL(clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(platformName),
                            platformName, nullptr),
          "clGetPlatformInfo");

  checkCL(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(deviceName),
                          deviceName, nullptr),
          "clGetDeviceInfo");

  std::cout << "OpenCL platform: " << platformName << '\n';
  std::cout << "OpenCL device: " << deviceName << '\n';
  std::cout << "Device type: " << deviceArg << '\n';

  // Create one context and one command queue.
  cl_int err;

  cl_context context =
      clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
  checkCL(err, "clCreateContext");

  cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
  checkCL(err, "clCreateCommandQueue");

  std::cout << "OpenCL context and command queue initialized.\n";

  // Allocate GPU buffers and copy model parameters.
  auto createBuffer = [&](size_t count, const float *data) {
    cl_int status;
    cl_mem buffer = clCreateBuffer(
        context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, count * sizeof(float),
        const_cast<float *>(data), &status);
    checkCL(status, "clCreateBuffer");
    return buffer;
  };

  cl_mem inputBuffer = createBuffer(INPUT_SIZE, input.data());

  cl_mem conv1WeightBuffer =
      createBuffer(conv1Weights.size(), conv1Weights.data());
  cl_mem conv1BiasBuffer = createBuffer(conv1Bias.size(), conv1Bias.data());

  cl_mem conv2WeightBuffer =
      createBuffer(conv2Weights.size(), conv2Weights.data());
  cl_mem conv2BiasBuffer = createBuffer(conv2Bias.size(), conv2Bias.data());

  cl_mem fc1WeightBuffer = createBuffer(fc1Weights.size(), fc1Weights.data());
  cl_mem fc1BiasBuffer = createBuffer(fc1Bias.size(), fc1Bias.data());

  cl_mem fc2WeightBuffer = createBuffer(fc2Weights.size(), fc2Weights.data());
  cl_mem fc2BiasBuffer = createBuffer(fc2Bias.size(), fc2Bias.data());

  // Intermediate feature maps and final output.
  auto createOutputBuffer = [&](size_t count) {
    cl_int status;
    cl_mem buffer = clCreateBuffer(context, CL_MEM_READ_WRITE,
                                   count * sizeof(float), nullptr, &status);
    checkCL(status, "clCreateBuffer output");
    return buffer;
  };

  cl_mem conv1Buffer = createOutputBuffer(CONV1_SIZE);
  cl_mem pool1Buffer = createOutputBuffer(POOL1_SIZE);
  cl_mem conv2Buffer = createOutputBuffer(CONV2_SIZE);
  cl_mem pool2Buffer = createOutputBuffer(POOL2_SIZE);
  cl_mem fc1Buffer = createOutputBuffer(FC1_SIZE);
  cl_mem fc2Buffer = createOutputBuffer(FC2_SIZE);

  std::cout << deviceLabel << " buffers allocated successfully.\n";
  // Load all six OpenCL kernel source files.
  std::string kernelSource;

  const char *kernelFiles[] = {"conv1.cl",    "maxpool1.cl", "conv2.cl",
                               "maxpool2.cl", "fc1.cl",      "fc2.cl"};

  for (const char *filename : kernelFiles) {
    kernelSource += loadText(filename);
    kernelSource += "\n";
  }

  const char *sourcePtr = kernelSource.c_str();
  size_t sourceSize = kernelSource.size();

  cl_program program =
      clCreateProgramWithSource(context, 1, &sourcePtr, &sourceSize, &err);
  checkCL(err, "clCreateProgramWithSource");

  err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);

  if (err != CL_SUCCESS) {
    size_t logSize = 0;

    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr,
                          &logSize);

    std::string buildLog(logSize, '\0');

    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize,
                          buildLog.data(), nullptr);

    std::cerr << "Kernel build failed:\n" << buildLog << '\n';
    return 1;
  }

  std::cout << "All six OpenCL kernels built successfully.\n";

  // Create six kernel objects from the unified program.
  cl_kernel conv1Kernel = clCreateKernel(program, "conv1_relu", &err);
  checkCL(err, "Create conv1 kernel");

  cl_kernel pool1Kernel = clCreateKernel(program, "maxpool1x2", &err);
  checkCL(err, "Create maxpool1 kernel");

  cl_kernel conv2Kernel = clCreateKernel(program, "conv2_relu", &err);
  checkCL(err, "Create conv2 kernel");

  cl_kernel pool2Kernel = clCreateKernel(program, "maxpool2x2", &err);
  checkCL(err, "Create maxpool2 kernel");

  cl_kernel fc1Kernel = clCreateKernel(program, "fc1_relu", &err);
  checkCL(err, "Create fc1 kernel");

  cl_kernel fc2Kernel = clCreateKernel(program, "fc2", &err);
  checkCL(err, "Create fc2 kernel");

  std::cout << "All six kernel objects created successfully.\n";
  // Helper for setting OpenCL buffer arguments.
  auto setArg = [&](cl_kernel kernel, cl_uint index, cl_mem buffer) {
    checkCL(clSetKernelArg(kernel, index, sizeof(cl_mem), &buffer),
            "clSetKernelArg");
  };

  // Conv1 + ReLU.
  setArg(conv1Kernel, 0, inputBuffer);
  setArg(conv1Kernel, 1, conv1WeightBuffer);
  setArg(conv1Kernel, 2, conv1BiasBuffer);
  setArg(conv1Kernel, 3, conv1Buffer);

  // MaxPool1.
  setArg(pool1Kernel, 0, conv1Buffer);
  setArg(pool1Kernel, 1, pool1Buffer);

  // Conv2 + ReLU.
  setArg(conv2Kernel, 0, pool1Buffer);
  setArg(conv2Kernel, 1, conv2WeightBuffer);
  setArg(conv2Kernel, 2, conv2BiasBuffer);
  setArg(conv2Kernel, 3, conv2Buffer);

  // MaxPool2.
  setArg(pool2Kernel, 0, conv2Buffer);
  setArg(pool2Kernel, 1, pool2Buffer);

  // FC1 + ReLU.
  setArg(fc1Kernel, 0, pool2Buffer);
  setArg(fc1Kernel, 1, fc1WeightBuffer);
  setArg(fc1Kernel, 2, fc1BiasBuffer);
  setArg(fc1Kernel, 3, fc1Buffer);

  // FC2.
  setArg(fc2Kernel, 0, fc1Buffer);
  setArg(fc2Kernel, 1, fc2WeightBuffer);
  setArg(fc2Kernel, 2, fc2BiasBuffer);
  setArg(fc2Kernel, 3, fc2Buffer);

  std::cout << "All kernel arguments configured successfully.\n";
  // Execute the complete CNN pipeline on the GPU.
  const size_t conv1Global[] = {32, 32, 32};
  const size_t pool1Global[] = {16, 16, 32};
  const size_t conv2Global[] = {16, 16, 64};
  const size_t pool2Global[] = {8, 8, 64};
  const size_t fc1Global[] = {128};
  const size_t fc2Global[] = {10};

  checkCL(clEnqueueNDRangeKernel(queue, conv1Kernel, 3, nullptr, conv1Global,
                                 nullptr, 0, nullptr, nullptr),
          "Enqueue Conv1");

  checkCL(clEnqueueNDRangeKernel(queue, pool1Kernel, 3, nullptr, pool1Global,
                                 nullptr, 0, nullptr, nullptr),
          "Enqueue MaxPool1");

  checkCL(clEnqueueNDRangeKernel(queue, conv2Kernel, 3, nullptr, conv2Global,
                                 nullptr, 0, nullptr, nullptr),
          "Enqueue Conv2");

  checkCL(clEnqueueNDRangeKernel(queue, pool2Kernel, 3, nullptr, pool2Global,
                                 nullptr, 0, nullptr, nullptr),
          "Enqueue MaxPool2");

  checkCL(clEnqueueNDRangeKernel(queue, fc1Kernel, 1, nullptr, fc1Global,
                                 nullptr, 0, nullptr, nullptr),
          "Enqueue FC1");

  checkCL(clEnqueueNDRangeKernel(queue, fc2Kernel, 1, nullptr, fc2Global,
                                 nullptr, 0, nullptr, nullptr),
          "Enqueue FC2");

  checkCL(clFinish(queue), "Finish CNN pipeline");

  std::cout << "All six CNN stages executed successfully on the " << deviceLabel << ".\n";
  // Read final GPU logits.
  std::vector<float> gpuLogits(FC2_SIZE);

  checkCL(clEnqueueReadBuffer(queue, fc2Buffer, CL_TRUE, 0,
                              FC2_SIZE * sizeof(float), gpuLogits.data(), 0,
                              nullptr, nullptr),
          "Read final GPU logits");

  // Load PyTorch reference logits.
  auto referenceLogits = loadBinary("fc2_reference.bin", FC2_SIZE);

  // Compare GPU and PyTorch results.
  float maxError = 0.0f;
  double squaredError = 0.0;

  int gpuPrediction = 0;
  int referencePrediction = 0;

  for (size_t i = 0; i < FC2_SIZE; ++i) {
    float error = std::fabs(gpuLogits[i] - referenceLogits[i]);

    maxError = std::max(maxError, error);
    squaredError += error * error;

    if (gpuLogits[i] > gpuLogits[gpuPrediction])
      gpuPrediction = static_cast<int>(i);

    if (referenceLogits[i] > referenceLogits[referencePrediction])
      referencePrediction = static_cast<int>(i);
  }

  const double rmse = std::sqrt(squaredError / FC2_SIZE);

  std::cout << "\n========== CNN Inference Results ==========\n";
  std::cout << "Maximum absolute error: " << maxError << '\n';
  std::cout << "RMSE: " << rmse << '\n';

  std::cout << deviceLabel << " prediction: " << classNames[gpuPrediction] << " (class "
            << gpuPrediction << ")\n";

  std::cout << "PyTorch prediction: " << classNames[referencePrediction]
            << " (class " << referencePrediction << ")\n";

  std::cout << "\nClass logits:\n";

  for (size_t i = 0; i < FC2_SIZE; ++i) {
    std::cout << classNames[i] << ": " << deviceLabel << "=" << gpuLogits[i]
              << ", PyTorch=" << referenceLogits[i] << '\n';
  }
      // Validate numerical agreement with the PyTorch reference.
    const float tolerance = 1.0e-4f;

    const bool predictionMatches =
        gpuPrediction == referencePrediction;

    const bool numericalMatch =
        maxError <= tolerance;

    std::cout << "\n========== Validation ==========\n";
    std::cout << "Tolerance: " << tolerance << '\n';
    std::cout << "Prediction match: "
              << (predictionMatches ? "PASS" : "FAIL") << '\n';
    std::cout << "Numerical match: "
              << (numericalMatch ? "PASS" : "FAIL") << '\n';

    if (!predictionMatches || !numericalMatch)
    {
        std::cerr << "CNN inference validation FAILED.\n";
        return 2;
    }

    std::cout << "CNN inference validation PASSED.\n";
  // Release kernel objects and program.
  clReleaseKernel(conv1Kernel);
  clReleaseKernel(pool1Kernel);
  clReleaseKernel(conv2Kernel);
  clReleaseKernel(pool2Kernel);
  clReleaseKernel(fc1Kernel);
  clReleaseKernel(fc2Kernel);

  clReleaseProgram(program);
  // Release buffers.
  clReleaseMemObject(inputBuffer);

  clReleaseMemObject(conv1WeightBuffer);
  clReleaseMemObject(conv1BiasBuffer);
  clReleaseMemObject(conv2WeightBuffer);
  clReleaseMemObject(conv2BiasBuffer);
  clReleaseMemObject(fc1WeightBuffer);
  clReleaseMemObject(fc1BiasBuffer);
  clReleaseMemObject(fc2WeightBuffer);
  clReleaseMemObject(fc2BiasBuffer);

  clReleaseMemObject(conv1Buffer);
  clReleaseMemObject(pool1Buffer);
  clReleaseMemObject(conv2Buffer);
  clReleaseMemObject(pool2Buffer);
  clReleaseMemObject(fc1Buffer);
  clReleaseMemObject(fc2Buffer);

  clReleaseCommandQueue(queue);

  return 0;
}