#include <metal_stdlib>
using namespace metal;

// MARK: - Preprocessing

// Splits the camera frame, already scaled to the model's input size, into the planar (3, H, W)
// float16 layout of the model input, and keeps a copy of it for display.
kernel void split_planar(texture2d<half, access::read> scaled [[texture(0)]],
                         texture2d<half, access::write> planes [[texture(1)]],
                         texture2d<half, access::write> display [[texture(2)]],
                         uint2 gid [[thread_position_in_grid]])
{
    uint width = scaled.get_width(), height = scaled.get_height();
    if (gid.x >= width || gid.y >= height) return;
    half4 c = clamp(scaled.read(gid), 0.0h, 1.0h);
    planes.write(half4(c.r), gid);
    planes.write(half4(c.g), uint2(gid.x, gid.y + height));
    planes.write(half4(c.b), uint2(gid.x, gid.y + height * 2));
    display.write(half4(c.rgb, 1.0h), gid);
}

// MARK: - Display

struct Varyings
{
    float4 position [[position]];
    float2 uv;
};

// A triangle that covers the viewport.
vertex Varyings fullscreen_vertex(uint vid [[vertex_id]])
{
    float2 p = float2((vid << 1) & 2, vid & 2);
    Varyings out;
    out.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = float2(p.x, 1.0 - p.y);
    return out;
}

fragment half4 color_fragment(Varyings in [[stage_in]],
                              texture2d<half> color [[texture(0)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return half4(color.sample(s, in.uv).rgb, 1.0h);
}

// Turbo colormap, polynomial approximation by Ruofei Du of Anton Mikhailov's design:
// https://gist.github.com/mikhailov-work/0d177465a8151eb6ede1768d51d476c7
// Copyright 2019 Google LLC. SPDX-License-Identifier: Apache-2.0
// TurboColormap.swift holds the same polynomial for the color bar.
static float3 turbo(float x)
{
    const float4 r4 = float4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const float4 g4 = float4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const float4 b4 = float4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const float2 r2 = float2(-152.94239396, 59.28637943);
    const float2 g2 = float2(4.27729857, 2.82956604);
    const float2 b2 = float2(-89.90310912, 27.34824973);
    float4 v4 = float4(1.0, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return float3(dot(v4, r4) + dot(v2, r2), dot(v4, g4) + dot(v2, g2), dot(v4, b4) + dot(v2, b2));
}

// Must match DepthUniforms in DepthRenderer.swift.
struct DepthUniforms
{
    float metricScale; // meters = metricScale / inverse depth
    float nearDepth;   // meters
    float farDepth;    // meters
};

// Maps metric depth linearly from [near, far] to the colormap, red near and blue far,
// clamping what lies outside the range.
fragment half4 depth_fragment(Varyings in [[stage_in]],
                              texture2d<float> inverseDepth [[texture(0)]],
                              constant DepthUniforms& u [[buffer(0)]])
{
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float meters = u.metricScale / max(inverseDepth.sample(s, in.uv).r, 1e-6);
    float t = saturate((meters - u.nearDepth) / max(u.farDepth - u.nearDepth, 1e-3));
    return half4(half3(saturate(turbo(1.0 - t))), 1.0h);
}
