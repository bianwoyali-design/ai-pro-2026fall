#include "ops/activation.h"
#include "ops/conv2d.h"
#include "ops/cross_entropy.h"
#include "ops/linear.h"
#include "ops/max_pool2d.h"
#include "ops/softmax.h"
#include "tensor/device.h"
#include "tensor/tensor.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <sstream>
#include <vector>

namespace py = pybind11;

using mytensor::Device;
using Tensor = mytensor::Tensor<float>;

namespace {

using FloatArray =
    py::array_t<float, py::array::c_style | py::array::forcecast>;

Tensor from_numpy(const FloatArray &arr, Device device) {
  std::vector<uint64_t> shape(arr.shape(), arr.shape() + arr.ndim());
  Tensor t(shape, Device::CPU);
  std::copy_n(arr.data(), t.numel(), t.data());
  return device == Device::GPU ? t.gpu() : t;
}

py::array_t<float> to_numpy(const Tensor &t) {
  Tensor h = t.cpu();
  const auto shape = h.shape();
  py::array_t<float> arr(std::vector<py::ssize_t>(shape.begin(), shape.end()));
  std::copy_n(h.data(), h.numel(), arr.mutable_data());
  return arr;
}

std::string repr(const Tensor &t) {
  std::ostringstream os;
  os << "Tensor(shape=[";
  const auto shape = t.shape();
  for (size_t i = 0; i < shape.size(); ++i)
    os << (i ? ", " : "") << shape[i];
  os << "], device=" << (t.device() == Device::CPU ? "CPU" : "GPU") << ")";
  return os.str();
}
} // namespace

PYBIND11_MODULE(_C, m) {
  py::enum_<Device>(m, "Device")
      .value("CPU", Device::CPU)
      .value("GPU", Device::GPU);

  py::class_<Tensor>(m, "Tensor")
      // arg_v: the third argument is how the default shows up in signatures
      // and generated stubs (otherwise it renders as "<Device.CPU: 0>").
      .def(py::init<const std::vector<uint64_t>, Device>(), py::arg("shape"),
           py::arg_v("device", Device::CPU, "Device.CPU"))
      .def_static("from_numpy", &from_numpy, py::arg("array"),
                  py::arg_v("device", Device::CPU, "Device.CPU"))
      .def("numpy", &to_numpy)
      .def_property_readonly("shape", &Tensor::shape)
      .def_property_readonly("device", &Tensor::device)
      .def("numel", &Tensor::numel)
      .def("cpu", &Tensor::cpu)
      .def("gpu", &Tensor::gpu)
      .def("clone", &Tensor::clone)
      .def("__repr__", &repr);

  m.def("relu", &mytensor::relu<float>, py::arg("x"));
  m.def("relu_backward", &mytensor::relu_backward<float>, py::arg("x"),
        py::arg("grad_output"));
  m.def("sigmoid", &mytensor::sigmoid<float>, py::arg("x"));
  m.def("sigmoid_backward", &mytensor::sigmoid_backward<float>, py::arg("y"),
        py::arg("grad_output"));

  m.def("softmax", &mytensor::softmax, py::arg("x"));

  m.def("cross_entropy", &mytensor::cross_entropy, py::arg("logits"),
        py::arg("label"), "Returns (loss, prob).");
  m.def("cross_entropy_backward", &mytensor::cross_entropy_backward,
        py::arg("prob"), py::arg("label"));

  m.def("linear", &mytensor::linear, py::arg("x"), py::arg("weight"),
        py::arg("bias"));
  m.def("linear_backward", &mytensor::linear_backward, py::arg("x"),
        py::arg("weight"), py::arg("grad_output"),
        "Returns (grad_x, grad_weight, grad_bias).");

  m.def("max_pool2d", &mytensor::max_pool2d, py::arg("x"),
        py::arg("kernel_size") = 2, py::arg("stride") = 2,
        py::arg("padding") = 0, "Returns (y, mask).");
  m.def("max_pool2d_backward", &mytensor::max_pool2d_backward, py::arg("x"),
        py::arg("mask"), py::arg("grad_output"), py::arg("kernel_size") = 2,
        py::arg("stride") = 2, py::arg("padding") = 0);

  m.def("conv2d", &mytensor::conv2d, py::arg("x"), py::arg("weight"),
        py::arg("bias"));
  m.def("conv2d_backward", &mytensor::conv2d_backward, py::arg("x"),
        py::arg("weight"), py::arg("grad_output"),
        "Returns (grad_x, grad_weight, grad_bias).");
}