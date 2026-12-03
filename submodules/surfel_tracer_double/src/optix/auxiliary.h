#pragma once
#include <iostream>
#include <cstdint>
#include <cmath>

#include <cuda.h>
#include <cuda_runtime.h>

#include <glm/glm.hpp>
#define MAX_BUFFER_SIZE 16
#define T_SCENE_MAX 100.0f
#define MAX_FEATURE_SIZE 12

namespace surfel_tracer{

__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {
	1.0925484305920792f,
	-1.0925484305920792f,
	0.31539156525252005f,
	-1.0925484305920792f,
	0.5462742152960396f
};
__device__ const float SH_C3[] = {
	-0.5900435899266435f,
	2.890611442640554f,
	-0.4570457994644658f,
	0.3731763325901154f,
	-0.4570457994644658f,
	1.445305721320277f,
	-0.5900435899266435f
};

template <typename T>
__forceinline__ __host__ __device__ void host_device_swap(T& a, T& b) {
    T c(a); a=b; b=c;
}

__forceinline__ __device__ void atomic_add(float* addr, glm::vec3 value) {
    atomicAdd(addr, value.x);
    atomicAdd(addr+1, value.y);
    atomicAdd(addr+2, value.z);
}

struct HitInfo {
    float t;
    int primIdx;
};

__device__ glm::vec3 compute_light_forward(const float* primitive, const glm::vec3 dir_norm, const glm::vec3 normal)
{
//     glm::vec3 diffuse_color = {0,0,0};
//     glm::vec3 spec_color = {0,0,0};
    int num_primitives = 3;
    glm::vec3 color = {0,0,0};
    for (uint32_t i = 0; i < num_primitives; i++){
        // convert theta and phi to x, y, z
        float r = primitive[i * 7 + 0];
        float g = primitive[i * 7 + 1];
        float b = primitive[i * 7 + 2];
        float theta = primitive[i * 7 + 3];
        float phi = primitive[i * 7 + 4];
        float beta = primitive[i * 7 + 5];
        float dist = primitive[i * 7 + 6];


        // theta range [0, pi], phi range [0, 2pi]
        glm::vec3 dir_beta_mean = {
            sin(theta) * cos(phi),
            sin(theta) * sin(phi),
            cos(theta)
        };

        // Compute the dot product between dir and dir_beta_mean
        float dot_spec = dir_norm.x * dir_beta_mean.x + dir_norm.y * dir_beta_mean.y + dir_norm.z * dir_beta_mean.z;
        // float dot_diffuse = normal.x * dir_beta_mean.x + normal.y * dir_beta_mean.y + normal.z * dir_beta_mean.z;

        // Compute the beta term
        float specTerm = 0.0f;
        // float diffuseTerm = 0.0f;
        // if (dot_diffuse > 0){
        //     diffuseTerm = dot_diffuse * __expf(-dist);
        // }
        if (dot_spec > 0){
            specTerm = __powf(dot_spec, 4 * __expf(beta));
        }
//         if (diffuseTerm == 0.0f){
//             clamped[3 * idx + i] = false;
//         }
        // compute the color
        color.x += specTerm * r;
        color.y += specTerm * g;
        color.z += specTerm * b;
        // color.x += diffuseTerm * r + specTerm * r;
        // color.y += diffuseTerm * g + specTerm * g;
        // color.z += diffuseTerm * b + specTerm * b;
//        color[3] += specTerm * r;
//        color[4] += specTerm * g;
//        color[5] += specTerm * b;
    }
    return color;
}
__device__ void compute_light_bwd(
        const float* primitive,           // [num_primitives, 7]
        const glm::vec3 dir_norm,            // [3] Direction vector
        const glm::vec3 normal,
        // Gradient input (w.r.t. output colors)
        const glm::vec3 dL_dcolor,           // [3] Gradients: [dL/dr, dL/dg, dL/db]
        // Gradient outputs (w.r.t. input parameters)
        float* v_primitives                // [num_primitives, 7] Gradients for primitives
    ){
        int num_primitives = 3;
//        float v_color_in[6] = {0};
//        for (int i=0;i<6;i++){
//            v_color_in[i] = dL_dcolor[idx * 6 + i];
//        }
//         float v_color_in[3] = {0};
//         for (int i=0;i<3;i++){
//             v_color_in[i] = dL_dcolor[idx * 3 + i];
//         }
        float v_primitive[21] = {0};
        // Iterate over each primitive
        for (uint32_t i = 0; i < num_primitives; i++){
//             if (clamped[3 * idx + i] == false){
//                 continue;
//             }
            // Extract primitive parameters
            float r = primitive[i * 7 + 0];
            float g = primitive[i * 7 + 1];
            float b = primitive[i * 7 + 2];
            float theta = primitive[i * 7 + 3];
            float phi = primitive[i * 7 + 4];
            float beta = primitive[i * 7 + 5];
            float dist = primitive[i * 7 + 6];
//             float tmp = r+g+b+theta+phi+beta+dist;

            // Compute sine and cosine values for theta and phi
            float sin_theta = sin(theta);
            float cos_theta = cos(theta);
            float sin_phi = sin(phi);
            float cos_phi = cos(phi);

            // Compute direction vector of primitive
            glm::vec3 dir_beta_mean = {
                sin_theta * cos_phi,
                sin_theta * sin_phi,
                cos_theta
            };
//             printf("tmp=%+.6e\n", dir_norm.x + dir_norm.y + dir_norm.z);

            // Compute the dot product between dir_norm and dir_beta_mean
            float dot_spec = dir_norm.x * dir_beta_mean.x + dir_norm.y * dir_beta_mean.y + dir_norm.z * dir_beta_mean.z;
            // float dot_diffuse = normal.x * dir_beta_mean.x + normal.y * dir_beta_mean.y + normal.z * dir_beta_mean.z;

            // Compute the beta term
            float specTerm = 0.0f;
            // float diffuseTerm = 0.0f;
            // if (dot_diffuse > 0){
            //     diffuseTerm = dot_diffuse * __expf(-dist);
            // }
            if (dot_spec > 0){
                specTerm = __powf(dot_spec, 4 * __expf(beta));
            }
//                 betaTerm = dot / (4 * __expf(dist));

            // Compute gradients w.r.t. color contributions (r, g, b)
            // dL/dr_i = v_color_in[0] * betaTerm
            // dL/dg_i = v_color_in[1] * betaTerm
            // dL/db_i = v_color_in[2] * betaTerm
            // v_primitive[i * 7 + 0] += dL_dcolor.x * diffuseTerm;
            // v_primitive[i * 7 + 1] += dL_dcolor.y * diffuseTerm;
            // v_primitive[i * 7 + 2] += dL_dcolor.z * diffuseTerm;
            v_primitive[i * 7 + 0] += dL_dcolor.x * specTerm;
            v_primitive[i * 7 + 1] += dL_dcolor.y * specTerm;
            v_primitive[i * 7 + 2] += dL_dcolor.z * specTerm;
//             v_primitive[i * 7 + 0] += v_color_in[0] * specTerm;
//             v_primitive[i * 7 + 1] += v_color_in[1] * specTerm;
//             v_primitive[i * 7 + 2] += v_color_in[2] * specTerm;

            // Initialize gradients for theta, phi, beta
            float grad_theta = 0.0f;
            float grad_phi = 0.0f;
            float grad_beta = 0.0f;
            float grad_dist = 0.0f;
            float exp_beta = __expf(beta);
            float exponent = 4.0f * exp_beta;
            // float tmp = __expf(-dist);
            float tmp = 1.0f;
            // float grad_diffuse = dL_dcolor.x * r + dL_dcolor.y * g + dL_dcolor.z * b;
//             float grad_spec = v_color_in[3] * r + v_color_in[4] * g + v_color_in[5] * b;
            float grad_spec = dL_dcolor.x * r + dL_dcolor.y * g + dL_dcolor.z * b;
            // Proceed only if dot > 0 to avoid invalid gradients
//             if (dot_diffuse > 0.0f){
//                 // Compute gradients w.r.t. theta and phi
//                 float d_diffusedot_d_theta = normal.x * (cos_theta * cos_phi) + normal.y * (cos_theta * sin_phi) - normal.z * sin_theta;
//                 float d_diffusedot_d_phi = -normal.x * sin_theta * sin_phi + normal.y * sin_theta * cos_phi;
//                 float d_diffuse_d_theta = tmp * d_diffusedot_d_theta;
//                 float d_diffuse_d_phi = tmp * d_diffusedot_d_phi;
//                 float d_diffuse_d_dist = - diffuseTerm;

//                 // Compute gradients w.r.t. theta, phi, beta
//                 grad_theta += grad_diffuse * d_diffuse_d_theta;
//                 grad_phi += grad_diffuse * d_diffuse_d_phi;
//                 grad_dist += grad_diffuse * d_diffuse_d_dist;
//             }
            if (dot_spec > 0.0f){
                float d_specdot_d_theta = dir_norm.x * (cos_theta * cos_phi) + dir_norm.y * (cos_theta * sin_phi) - dir_norm.z * sin_theta;
                float d_specdot_d_phi = -dir_norm.x * sin_theta * sin_phi + dir_norm.y * sin_theta * cos_phi;
                float d_spec_d_theta = exponent * __powf(dot_spec, exponent -1) * tmp * d_specdot_d_theta;
                float d_spec_d_phi = exponent * __powf(dot_spec, exponent -1) * tmp * d_specdot_d_phi;
                float ln_dot = logf(dot_spec);
                float d_spec_d_beta = exponent * __powf(dot_spec, exponent) * tmp * ln_dot;
                float d_spec_d_dist = - specTerm;
                grad_theta += grad_spec * d_spec_d_beta;
                grad_phi += grad_spec * d_spec_d_phi;
                grad_beta += grad_spec * d_spec_d_beta;
                // grad_dist += grad_spec * d_spec_d_dist;
                grad_dist = 0.0f;
            }

            // Assign gradients to primitives

            v_primitive[i * 7 + 3] += grad_theta; // grad_theta
            v_primitive[i * 7 + 4] += grad_phi;   // grad_phi
            v_primitive[i * 7 + 5] += grad_beta;  // grad_beta
            v_primitive[i * 7 + 6] += grad_dist;  // grad_dist
        }
        for (uint32_t i = 0; i < 21; i++){
            atomicAdd(&v_primitives[i], v_primitive[i]);
//             printf("   i=%02u, v_primitive=%+.6e, v_primitives_after=%+.6e\n",
//                i, v_primitive[i], v_primitives[idx * 21 + i]);
        }
    }
__device__ glm::vec3 computeColorFromSH_forward(int deg, glm::vec3 dir, const glm::vec3* sh)
{
	glm::vec3 result = SH_C0 * sh[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[4] +
				SH_C2[1] * yz * sh[5] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
				SH_C2[3] * xz * sh[7] +
				SH_C2[4] * (xx - yy) * sh[8];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
					SH_C3[1] * xy * z * sh[10] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
					SH_C3[5] * z * (xx - yy) * sh[14] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
			}
		}
	}
	result = result + 0.5f;
	return max(result, 0.0f);
}

__device__ void computeColorFromSH_backward(const int deg, const glm::vec3 dir, const glm::vec3* sh, const glm::vec3 dL_dcolor, glm::vec3 dL_dray_d, glm::vec3* dL_dsh)
{
    atomic_add((float*)dL_dsh, SH_C0 * dL_dcolor);
	if (deg > 0)
	{
        
        float x = dir.x;
        float y = dir.y;
        float z = dir.z;

		float dRGBdsh1 = -SH_C1 * y;
		float dRGBdsh2 = SH_C1 * z;
		float dRGBdsh3 = -SH_C1 * x;
        atomic_add((float*)(dL_dsh+1), dRGBdsh1 * dL_dcolor);
        atomic_add((float*)(dL_dsh+2), dRGBdsh2 * dL_dcolor);
        atomic_add((float*)(dL_dsh+3), dRGBdsh3 * dL_dcolor);

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float dRGBdsh4 = SH_C2[0] * xy;
			float dRGBdsh5 = SH_C2[1] * yz;
			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
			float dRGBdsh7 = SH_C2[3] * xz;
			float dRGBdsh8 = SH_C2[4] * (xx - yy);
            atomic_add((float*)(dL_dsh+4), dRGBdsh4 * dL_dcolor);
            atomic_add((float*)(dL_dsh+5), dRGBdsh5 * dL_dcolor);
            atomic_add((float*)(dL_dsh+6), dRGBdsh6 * dL_dcolor);
            atomic_add((float*)(dL_dsh+7), dRGBdsh7 * dL_dcolor);
            atomic_add((float*)(dL_dsh+8), dRGBdsh8 * dL_dcolor);

			if (deg > 2)
			{
				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
				float dRGBdsh10 = SH_C3[1] * xy * z;
				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
                atomic_add((float*)(dL_dsh+9), dRGBdsh9 * dL_dcolor);
                atomic_add((float*)(dL_dsh+10), dRGBdsh10 * dL_dcolor);
                atomic_add((float*)(dL_dsh+11), dRGBdsh11 * dL_dcolor);
                atomic_add((float*)(dL_dsh+12), dRGBdsh12 * dL_dcolor);
                atomic_add((float*)(dL_dsh+13), dRGBdsh13 * dL_dcolor);
                atomic_add((float*)(dL_dsh+14), dRGBdsh14 * dL_dcolor);
                atomic_add((float*)(dL_dsh+15), dRGBdsh15 * dL_dcolor);
			}
		}
	}
}

}
