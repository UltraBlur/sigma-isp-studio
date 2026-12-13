#version 300 es
/* SIGMA ISP chain, stage for stage after fpSup/fpSup/lut/native/jfit.c.
 *
 * The camera does not call libm: jf_log2 (mantissa split + 5-term atanh series),
 * jf_exp2 (5-term Taylor on the fraction), jf_cbrt, jf_atan01 and jf_sincos_deg
 * are its own polynomials. They are reproduced here in float32 so the shader
 * matches the camera (and the Python engines) instead of drifting ~5e-3 away in
 * Lab with ideal maths.
 *
 * Order: M2/M1 + 2048-point tables -> luma preserve -> YCMAT -> CKNEE -> CEQ
 * (pair forward mod 360) -> YGAM -> inverse BT.601 -> Rec.709 code.
 */
precision highp float;
precision highp int;
precision highp sampler2D;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uImage;      // RGBA32F, linear camera RGB (white = 1)
uniform mat3 uCal;             // sensor calibration preset (identity by default)
uniform float uExposure;       // linear exposure multiplier 2^ev (default 1.0)
uniform vec3 uWbGain;          // linear white-balance fine-tune multipliers (default vec3(1.0))
uniform sampler2D uTone;       // 2048 x 1 RGBA32F: .r/.g/.b = the three tables
uniform mat3 uM2;
uniform mat3 uM1;
uniform float uSplit;          // 1 = luma preserve (M1 != M2)
uniform float uYcmat[7];       // yr yb yg cbr cbb crr crb
uniform float uDh[24];
uniform float uGs[24];
uniform float uGl[24];
uniform float uYgam[17];
uniform vec4 uKneeCb;          // (knee+, slope+, knee-, slope-)
uniform vec4 uKneeCr;
uniform float uKneeOn;
uniform float uAmount;         // 0..1, the LUT's strength
uniform int uView;             // 0 = ISP, 1 = ref/orig, 2 = wipe H, 8 = wipe V, 9 = side-by-side, 10 = butterfly
uniform float uSplitPos;
uniform sampler2D uCompare;    // pre-rendered stock Color Mode reference
uniform float uUseCompare;     // 1.0 = compare uCompare on left of split (and uView == 1)
uniform int uDisplayMode;      // 0 = raw ISP output codes (offscreen/uCompare), 1 = sRGB canvas, 2 = Display P3 canvas
uniform int uOutputEncoding;   // 0 = srgb-g22 (Studio default), 1 = legacy rec709-gamma24

const float WHITE = 1918.0;
const int NTONE = 2048;
// D65 Rec.709 -> Display P3 linear matrix (column-major for GLSL mat3),
// matching colorspace.from_xyz_matrix("p3d65") @ colorspace.to_xyz_matrix("709").
const mat3 M_709_TO_P3 = mat3(
    0.8224619687, 0.0331941989, 0.0170826307,
    0.1775380313, 0.9668058011, 0.0723974407,
    0.0000000000, 0.0000000000, 0.9105199286
);

vec3 safe_pow3(vec3 v, float e) {
    return vec3(
        v.r <= 0.0 ? 0.0 : pow(v.r, e),
        v.g <= 0.0 ? 0.0 : pow(v.g, e),
        v.b <= 0.0 ? 0.0 : pow(v.b, e)
    );
}

/* ---------------------------------------------------------------- jfit.c maths */
float jf_log2(float x) {
    // jfit.c jf_log2: the exponent straight out of the bit pattern, mantissa in [1, 2).
    // (frexp/ldexp are not reliably available in GLSL ES 3.00, so the C bit trick is
    // done with floatBitsToInt / intBitsToFloat, which are core.)
    int bits = floatBitsToInt(x);
    int e = ((bits >> 23) & 0xFF) - 127;
    float m = intBitsToFloat((bits & 0x007FFFFF) | 0x3F800000);
    float t = (m - 1.0) / (m + 1.0);
    float t2 = t * t;
    float poly = 0.33333333 + t2 * (0.2 + t2 * (0.14285714 + t2 * 0.11111111));
    return float(e) + 2.8853900817779268 * t * (1.0 + t2 * poly);
}

float jf_exp2(float x) {
    float i = floor(x);
    float f = x - i;
    float p = 1.0 + f * (0.69314718 + f * (0.24022651 + f * (0.05550411
              + f * (0.00961813 + f * 0.00133336))));
    float scale = intBitsToFloat((int(i) + 127) << 23);
    return scale * p;
}

float jf_pow24(float x) {
    return x <= 0.0 ? 0.0 : jf_exp2(2.4 * jf_log2(x));
}

float jf_cbrt(float x) {
    if (x <= 0.0) return 0.0;
    float y = jf_exp2(jf_log2(x) * 0.33333334);
    y = y - (y * y * y - x) / (3.0 * y * y);
    return y;
}

float jf_atan01(float t) {
    float t2 = t * t;
    return t * (0.99997726 + t2 * (-0.33262347 + t2 * (0.19354346 + t2 * (-0.11643287
              + t2 * (0.05265332 + t2 * -0.01172120)))));
}

float jf_atan2deg(float y, float x) {
    float ax = abs(x), ay = abs(y);
    if (ax == 0.0 && ay == 0.0) return 0.0;
    bool low = ay <= ax;
    float num = low ? ay : ax;
    float den = low ? (ax == 0.0 ? 1.0 : ax) : (ay == 0.0 ? 1.0 : ay);
    float at = jf_atan01(num / den);
    float a = low ? at : 1.5707963267948966 - at;
    if (x < 0.0) a = 3.141592653589793 - a;
    if (y < 0.0) a = -a;
    a *= 57.29577951308232;
    return a < 0.0 ? a + 360.0 : a;
}

void jf_sincos_deg(float d, out float s, out float c) {
    while (d >= 180.0) d -= 360.0;
    while (d < -180.0) d += 360.0;
    float sgn = 1.0;
    if (d > 90.0) { d = 180.0 - d; sgn = -1.0; }
    else if (d < -90.0) { d = -180.0 - d; sgn = -1.0; }
    float x = d * 0.017453292519943295;
    float x2 = x * x;
    s = x * (1.0 - x2 * (0.16666667 - x2 * (0.0083333310 - x2 * (0.00019840874
        - x2 * 2.7525562e-6))));
    c = sgn * (1.0 - x2 * (0.5 - x2 * (0.041666638 - x2 * (0.0013888378
        - x2 * (2.4760495e-5 - x2 * 2.6051615e-7)))));
}

/* ---------------------------------------------------------------- tone tables */
float tone_c(int ch, float idx) {
    idx = clamp(idx, 0.0, float(NTONE - 1));
    int i = min(int(floor(idx)), NTONE - 2);
    float f = idx - float(i);
    vec3 a = texelFetch(uTone, ivec2(i, 0), 0).rgb;
    vec3 b = texelFetch(uTone, ivec2(i + 1, 0), 0).rgb;
    vec3 v = mix(a, b, f);
    return ch == 0 ? v.r : (ch == 1 ? v.g : v.b);
}

float knee(float v, vec4 kn) {
    bool neg = v < 0.0;
    float x = abs(v);
    float k = neg ? kn.z : kn.x;
    float m = neg ? kn.w : kn.y;
    if (!(x > k)) return v;
    float o = k + (x - k) * m;
    return neg ? -o : o;
}

vec3 g_stage = vec3(0.0);
vec3 g_idx = vec3(0.0);

/* ---------------------------------------------------------------- the chain */
vec3 chain(vec3 c) {
    vec3 idx2 = clamp((uM2 * c) * WHITE, 0.0, float(NTONE - 1));
    g_idx = idx2 / float(NTONE - 1);
    vec3 rgb = clamp(vec3(tone_c(0, idx2.r), tone_c(1, idx2.g), tone_c(2, idx2.b)),
                     0.0, 1.0);

    if (uSplit > 0.5) {
        vec3 idx1 = clamp((uM1 * c) * WHITE, 0.0, float(NTONE - 1));
        vec3 t1 = clamp(vec3(tone_c(0, idx1.r), tone_c(1, idx1.g), tone_c(2, idx1.b)),
                        0.0, 1.0);
        float sh = 0.299 * (t1.r - rgb.r) + 0.587 * (t1.g - rgb.g) + 0.114 * (t1.b - rgb.b);
        rgb = clamp(rgb + sh, 0.0, 1.0);
    }

    g_stage = rgb;
    float yr = uYcmat[0], yb = uYcmat[1];
    float y = yr * rgb.r + (1.0 - yr - yb) * rgb.g + yb * rgb.b;
    float cb = uYcmat[3] * (rgb.r - rgb.g) + uYcmat[4] * (rgb.b - rgb.g);
    float cr = uYcmat[5] * (rgb.r - rgb.g) + uYcmat[6] * (rgb.b - rgb.g);

    if (uKneeOn > 0.5) {
        cb = knee(cb, uKneeCb);
        cr = knee(cr, uKneeCr);
    }

    g_stage = vec3(y, cb, cr);
    float th = jf_atan2deg(cr, cb);
    float ch = sqrt(cb * cb + cr * cr + 1e-30);

    float t = th / 15.0;
    int a = min(int(floor(t)), 23);
    float f = t - float(a);
    int a1 = (a + 1) % 24;
    float dd = uDh[a1] - uDh[a];
    if (dd < -15.0) dd += 360.0;
    float c2 = ch * (uGs[a] + (uGs[a1] - uGs[a]) * f);
    float h2 = th + uDh[a] + dd * f;
    float y2 = y + (uGl[a] + (uGl[a1] - uGl[a]) * f - 1.0) * ch;

    float ty = clamp(y2, 0.0, 1.0) * 16.0;
    int iy = min(int(floor(ty)), 15);
    float fy = ty - float(iy);
    y2 = uYgam[iy] + (uYgam[iy + 1] - uYgam[iy]) * fy;

    g_stage = vec3(y2, c2, h2 / 360.0);
    float sn, cs;
    jf_sincos_deg(h2, sn, cs);
    float cb2 = c2 * cs;
    float cr2 = c2 * sn;
    float kr = 0.299, kb = 0.114, kg = 1.0 - kr - kb;
    float R = y2 + 2.0 * (1.0 - kr) * cr2;
    float B = y2 + 2.0 * (1.0 - kb) * cb2;
    float G = (y2 - kr * R - kb * B) / kg;
    return vec3(R, G, B);
}

/* Lab of a Rec.709 code value (same jf_rgb_lab), for the readout only. */
vec3 rgb_to_lab(vec3 code) {
    float X = (0.4123907993 * jf_pow24(clamp(code.r, 0.0, 1.0))
             + 0.3575843394 * jf_pow24(clamp(code.g, 0.0, 1.0))
             + 0.1804807884 * jf_pow24(clamp(code.b, 0.0, 1.0))) / 0.95047;
    float Y = 0.2126390059 * jf_pow24(clamp(code.r, 0.0, 1.0))
            + 0.7151686788 * jf_pow24(clamp(code.g, 0.0, 1.0))
            + 0.0721923154 * jf_pow24(clamp(code.b, 0.0, 1.0));
    float Z = (0.0193308187 * jf_pow24(clamp(code.r, 0.0, 1.0))
             + 0.1191947798 * jf_pow24(clamp(code.g, 0.0, 1.0))
             + 0.9505321522 * jf_pow24(clamp(code.b, 0.0, 1.0))) / 1.08883;
    vec3 xyz = vec3(X, Y, Z);
    vec3 f = mix(7.787 * xyz + 16.0 / 116.0, vec3(jf_cbrt(X), jf_cbrt(Y), jf_cbrt(Z)),
                 step(vec3(0.008856), xyz));
    return vec3(116.0 * f.y - 16.0, 500.0 * (f.x - f.y), 200.0 * (f.y - f.z));
}

void main() {
    float divPx = max(fwidth(vUv.x), 1e-4);
    float sampleX = vUv.x;
    float compareX = vUv.x;
    if (uView == 9) {
        // Side-by-Side (2W x H): left [0,0.5) maps full [0,1] of A; right [0.5,1] maps full [0,1] of B
        if (vUv.x < 0.5) {
            sampleX = vUv.x * 2.0;
            compareX = vUv.x * 2.0;
        } else {
            sampleX = (vUv.x - 0.5) * 2.0;
        }
    } else if (uView == 10) {
        // Butterfly (2W x H): left [0,0.5) maps full [0,1] of A; right [0.5,1] mirrors full [1,0] of B
        if (vUv.x < 0.5) {
            sampleX = vUv.x * 2.0;
            compareX = vUv.x * 2.0;
        } else {
            sampleX = 1.0 - (vUv.x - 0.5) * 2.0;
        }
    }

    // the texture's first row is the image's top row; NDC y = -1 is the bottom
    // of the canvas, so flip v for uImage and keep uCompare's FBO v untouched
    vec2 uv = vec2(sampleX, 1.0 - vUv.y);
    vec3 camera_rgb = uCal * (texture(uImage, uv).rgb * uWbGain * uExposure);
    vec3 fitted = clamp(chain(camera_rgb), 0.0, 1.0);
    // the un-LUTed camera image is display-linear light: encode it into the same
    // output code space the fitted chain produces (2.2 by default, 2.4 legacy)
    float out_gamma = uOutputEncoding == 0 ? 2.2 : 2.4;
    vec3 original = vec3(pow(clamp(camera_rgb.r, 0.0, 1.0), 1.0 / out_gamma),
                         pow(clamp(camera_rgb.g, 0.0, 1.0), 1.0 / out_gamma),
                         pow(clamp(camera_rgb.b, 0.0, 1.0), 1.0 / out_gamma));
    vec3 code = mix(original, fitted, clamp(uAmount, 0.0, 1.0));
    vec3 left_ref = uUseCompare > 0.5 ? texture(uCompare, vec2(compareX, vUv.y)).rgb : original;
    bool is_debug_view = (uView >= 3 && uView <= 7);
    if (uView == 1) {
        code = left_ref;
    } else if (uView == 2) {
        code = vUv.x < uSplitPos ? left_ref : code;   // Wipe H (x is not flipped)
    } else if (uView == 8) {
        code = vUv.y > uSplitPos ? left_ref : code;   // Wipe V (vUv.y=1 is top)
    } else if (uView == 9 || uView == 10) {
        code = vUv.x < 0.5 ? left_ref : code;
        if (abs(vUv.x - 0.5) < 0.6 * divPx) {
            code = mix(code, vec3(0.08), 0.88);       // 1px-2px neutral dark center divider
        }
    } else if (uView == 3) {
        code = camera_rgb;            // debug: the raw camera RGB actually uploaded
    } else if (uView == 4) {
        code = vec3(0.25, 0.5, 0.75); // debug: plumbing probe, no texture involved
    } else if (uView == 5) {
        code = g_stage;               // debug: last stage marker from chain()
    } else if (uView == 7) {
        code = g_idx;                 // debug: the tone index each channel got
    } else if (uView == 6) {
        code = vec3(tone_c(0, 0.0), tone_c(0, 959.0), tone_c(0, 1918.0));  // tone probe
    }
    code = clamp(code, 0.0, 1.0);
    if (!is_debug_view) {
        if (uDisplayMode == 1) {
            // sRGB-primaries canvas with a pure 2.2 target: a 2.2 output code is
            // already the displayed value.  The 2.4/2.2 ratio only applies to an
            // explicitly legacy 709/2.4 output.
            if (uOutputEncoding == 1) {
                code = safe_pow3(code, 2.4 / 2.2);
            }
        } else if (uDisplayMode == 2) {
            // P3 canvas: decode with the output's own EOTF, transform linear
            // light once, re-encode with the display target (pure 2.2)
            vec3 lin709 = safe_pow3(code, out_gamma);
            vec3 linP3 = M_709_TO_P3 * lin709;
            code = safe_pow3(clamp(linP3, 0.0, 1.0), 1.0 / 2.2);
        }
    }
    fragColor = vec4(clamp(code, 0.0, 1.0), 1.0);
}
