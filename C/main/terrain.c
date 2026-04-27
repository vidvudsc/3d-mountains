#include "terrain.h"

static const char *kTerrainVertexShader =
    "#version 330\n"
    "in vec3 vertexPosition;\n"
    "in vec3 vertexNormal;\n"
    "in vec2 vertexTexCoord;\n"
    "in vec4 vertexColor;\n"
    "uniform mat4 mvp;\n"
    "uniform mat4 matModel;\n"
    "uniform mat4 matNormal;\n"
    "out vec3 fragPosition;\n"
    "out vec3 fragNormal;\n"
    "void main() {\n"
    "    vec4 worldPos = matModel * vec4(vertexPosition, 1.0);\n"
    "    fragPosition = worldPos.xyz;\n"
    "    fragNormal = normalize((matNormal * vec4(vertexNormal, 0.0)).xyz);\n"
    "    gl_Position = mvp * vec4(vertexPosition, 1.0);\n"
    "}\n";

static const char *kTerrainFragmentShader =
    "#version 330\n"
    "in vec3 fragPosition;\n"
    "in vec3 fragNormal;\n"
    "out vec4 finalColor;\n"
    "uniform sampler2D texture0;\n"
    "uniform vec3 uLightDir;\n"
    "uniform vec3 uCameraPos;\n"
    "uniform vec2 uTerrainSize;\n"
    "uniform vec2 uTexelSize;\n"
    "uniform float uMinHeight;\n"
    "uniform float uMaxHeight;\n"
    "uniform float uRockThreshold;\n"
    "uniform float uAlpha;\n"
    "#define PI 3.14159265358979\n"
    "float clamp01(float x) { return clamp(x, 0.0, 1.0); }\n"
    "vec2 hash(vec2 x) {\n"
    "    const vec2 k = vec2(0.3183099, 0.3678794);\n"
    "    x = x * k + k.yx;\n"
    "    return -1.0 + 2.0 * fract(16.0 * k * fract(x.x * x.y * (x.x + x.y)));\n"
    "}\n"
    "vec3 noised(vec2 p) {\n"
    "    vec2 i = floor(p);\n"
    "    vec2 f = fract(p);\n"
    "    vec2 u = f*f*f*(f*(f*6.0-15.0)+10.0);\n"
    "    vec2 du = 30.0*f*f*(f*(f-2.0)+1.0);\n"
    "    vec2 ga = hash(i + vec2(0.0, 0.0));\n"
    "    vec2 gb = hash(i + vec2(1.0, 0.0));\n"
    "    vec2 gc = hash(i + vec2(0.0, 1.0));\n"
    "    vec2 gd = hash(i + vec2(1.0, 1.0));\n"
    "    float va = dot(ga, f - vec2(0.0, 0.0));\n"
    "    float vb = dot(gb, f - vec2(1.0, 0.0));\n"
    "    float vc = dot(gc, f - vec2(0.0, 1.0));\n"
    "    float vd = dot(gd, f - vec2(1.0, 1.0));\n"
    "    float value = va + u.x*(vb - va) + u.y*(vc - va) + u.x*u.y*(va - vb - vc + vd);\n"
    "    vec2 deriv = ga + u.x*(gb - ga) + u.y*(gc - ga) + u.x*u.y*(ga - gb - gc + gd) +\n"
    "                 du * (u.yx*(va - vb - vc + vd) + vec2(vb, vc) - va);\n"
    "    return vec3(value, deriv);\n"
    "}\n"
    "vec3 fbmDetail(vec2 p) {\n"
    "    vec3 sum = vec3(0.0);\n"
    "    float amp = 0.5;\n"
    "    float freq = 1.0;\n"
    "    for (int i = 0; i < 5; i++) {\n"
    "        vec3 n = noised(p * freq);\n"
    "        sum.x += n.x * amp;\n"
    "        sum.yz += n.yz * amp * freq;\n"
    "        amp *= 0.5;\n"
    "        freq *= 2.02;\n"
    "    }\n"
    "    return sum;\n"
    "}\n"
    "vec3 Tonemap_ACES(vec3 x) {\n"
    "    const float a = 2.51;\n"
    "    const float b = 0.03;\n"
    "    const float c = 2.43;\n"
    "    const float d = 0.59;\n"
    "    const float e = 0.14;\n"
    "    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);\n"
    "}\n"
    "float decodeHeight(vec2 enc) {\n"
    "    return (enc.r * 65280.0 + enc.g * 255.0) / 65535.0;\n"
    "}\n"
    "void main() {\n"
    "    vec3 baseNormal = normalize(fragNormal);\n"
    "    vec3 lightDir = normalize(uLightDir);\n"
    "    vec3 viewDir = normalize(uCameraPos - fragPosition);\n"
    "    float heightNorm = clamp01((fragPosition.y - uMinHeight) / max(uMaxHeight - uMinHeight, 0.0001));\n"
    "    vec3 macroNoise = fbmDetail(fragPosition.xz * 0.038 + vec2(5.0, -9.0));\n"
    "    vec3 detailNoise = fbmDetail(fragPosition.xz * 0.145 + vec2(31.0, -17.0));\n"
    "    float breakup = clamp01(macroNoise.x * 0.5 + 0.5);\n"
    "    float breakupFine = clamp01(detailNoise.x * 0.5 + 0.5);\n"
    "    vec2 detailGrad = macroNoise.yz * 0.55 + detailNoise.yz * 0.12;\n"
    "    vec3 n = normalize(vec3(baseNormal.x - detailGrad.x * 0.24,\n"
    "                            max(0.28, baseNormal.y),\n"
    "                            baseNormal.z - detailGrad.y * 0.24));\n"
    "    float slope = 1.0 - clamp01(n.y);\n"
    "    float cliffMask = smoothstep(uRockThreshold * 0.70, uRockThreshold + 0.18, slope + (breakupFine - 0.5) * 0.12);\n"
    "    float shoreMask = 0.0;\n"
    "    float grassMask = smoothstep(0.04, 0.30, heightNorm + breakup * 0.05)\n"
    "                    * (1.0 - smoothstep(0.66, 0.92, heightNorm))\n"
    "                    * smoothstep(0.76, 0.96, n.y + breakupFine * 0.08)\n"
    "                    * (1.0 - cliffMask);\n"
    "    float treeMask = grassMask * smoothstep(0.52, 0.78, breakupFine) * smoothstep(0.82, 0.97, n.y);\n"
    "    float snowMask = 0.0;\n"
    "    float drainageMask = smoothstep(0.80, 1.0, breakupFine)\n"
    "                       * smoothstep(0.16, 0.62, heightNorm)\n"
    "                       * (1.0 - cliffMask) * 0.22;\n"
    "    vec3 cliffColor = vec3(0.22, 0.20, 0.20);\n"
    "    vec3 dirtColor = vec3(0.60, 0.50, 0.40);\n"
    "    vec3 treeColor = vec3(0.12, 0.26, 0.10);\n"
    "    vec3 grass1 = vec3(0.15, 0.30, 0.10);\n"
    "    vec3 grass2 = vec3(0.40, 0.50, 0.20);\n"
    "    vec3 sandColor = vec3(0.80, 0.70, 0.60);\n"
    "    vec3 snowColor = vec3(0.96, 0.97, 1.00);\n"
    "    vec3 grassColor = mix(grass1, grass2, smoothstep(0.35, 0.70, heightNorm + breakup * 0.16));\n"
    "    vec3 diffuse = mix(cliffColor, dirtColor, 1.0 - cliffMask);\n"
    "    diffuse = mix(diffuse, sandColor, shoreMask * (1.0 - cliffMask));\n"
    "    diffuse = mix(diffuse, grassColor, grassMask);\n"
    "    diffuse = mix(diffuse, treeColor, treeMask * 0.58);\n"
    "    diffuse = mix(diffuse, snowColor, snowMask);\n"
    "    diffuse = mix(diffuse, vec3(0.66, 0.65, 0.60), drainageMask * 0.18);\n"
    "    float cliffDetail = clamp01(detailNoise.x * 0.5 + 0.5);\n"
    "    vec3 cliffVariation = mix(vec3(0.27, 0.25, 0.24), vec3(0.43, 0.39, 0.35), cliffDetail);\n"
    "    cliffVariation *= 0.88 + breakupFine * 0.16;\n"
    "    diffuse = mix(diffuse, cliffVariation, cliffMask * smoothstep(0.18, 0.68, slope));\n"
    "    diffuse *= 1.0 + (breakup - 0.5) * 0.14;\n"
    "    vec3 ambientColor = vec3(0.30, 0.50, 0.70) * 0.048;\n"
    "    vec3 skyBounce = vec3(0.33, 0.46, 0.66) * (0.03 + 0.06 * clamp01(n.y));\n"
    "    vec3 sunColor = vec3(1.0, 0.98, 0.95) * 0.92;\n"
    "    float NoL = clamp01(dot(n, lightDir));\n"
    "    vec3 halfDir = normalize(lightDir + viewDir);\n"
    "    float NoH = clamp01(dot(n, halfDir));\n"
    "    float specPow = mix(16.0, 34.0, (1.0 - cliffMask) * 0.08);\n"
    "    float specular = pow(NoH, specPow) * 0.010 * NoL;\n"
    "    float occlusion = clamp01(0.92 - slope * 0.55 + breakup * 0.18);\n"
    "    float rim = pow(clamp01(1.0 - dot(viewDir, n)), 3.2) * 0.016;\n"
    "    vec3 color = diffuse * ambientColor * PI * (0.70 + 0.30 * clamp01(n.y));\n"
    "    color *= occlusion;\n"
    "    color += diffuse * skyBounce;\n"
    "    color += diffuse * sunColor * NoL * 0.20;\n"
    "    color += diffuse * sunColor * (dot(n, lightDir * vec3(1.0, -1.0, 1.0)) * 0.5 + 0.5) * 0.008;\n"
    "    color += sunColor * specular * 0.045;\n"
    "    color += vec3(0.36, 0.50, 0.72) * rim;\n"
    "    float dist = length(uCameraPos - fragPosition);\n"
    "    vec3 fogColor = vec3(0.42, 0.49, 0.56);\n"
    "    float fog = smoothstep(900.0, 1600.0, dist) * smoothstep(0.82, 0.98, heightNorm) * 0.012;\n"
    "    color = mix(color, fogColor, clamp01(fog));\n"
    "    color = Tonemap_ACES(color);\n"
    "    color = pow(color, vec3(1.0 / 2.2));\n"
    "    finalColor = vec4(color, uAlpha);\n"
    "}\n";

void FreeTerrain(TerrainGrid *terrain) {
    free(terrain->terrainY);
    free(terrain->terrainMeters);
    free(terrain->terrainDx);
    free(terrain->terrainDz);
    free(terrain->terrainSlope);
    memset(terrain, 0, sizeof(*terrain));
}

static void ComputeTerrainDerivatives(TerrainGrid *terrain) {
    for (int z = 0; z < terrain->height; z++) {
        for (int x = 0; x < terrain->width; x++) {
            int xl = (x > 0) ? x - 1 : x;
            int xr = (x + 1 < terrain->width) ? x + 1 : x;
            int zd = (z > 0) ? z - 1 : z;
            int zu = (z + 1 < terrain->height) ? z + 1 : z;

            float hL = terrain->terrainMeters[TerrainIndex(terrain, xl, z)];
            float hR = terrain->terrainMeters[TerrainIndex(terrain, xr, z)];
            float hD = terrain->terrainMeters[TerrainIndex(terrain, x, zd)];
            float hU = terrain->terrainMeters[TerrainIndex(terrain, x, zu)];

            float dx = (hR - hL) / (fabsf((float)(xr - xl)) * OBJ_HORIZONTAL_METERS + 0.0001f);
            float dz = (hU - hD) / (fabsf((float)(zu - zd)) * OBJ_HORIZONTAL_METERS + 0.0001f);
            int i = TerrainIndex(terrain, x, z);
            terrain->terrainDx[i] = dx;
            terrain->terrainDz[i] = dz;
            terrain->terrainSlope[i] = sqrtf(dx * dx + dz * dz);
        }
    }
}

static int TerrainGenIndex(int x, int z) {
    return z * TERRAIN_GEN_SIZE + x;
}

void DefaultTerrainGenSettings(TerrainGenSettings *settings, int seed) {
    settings->seed = (seed <= 0) ? 1337 : seed;
    settings->frequency = 0.004f;
    settings->amplitude = 1.0f;
    settings->heightPower = 1.5f;
    settings->octaves = 4;
    settings->lacunarity = 1.9f;
    settings->persistence = 0.5f;
    settings->droplets = 700000;
    settings->lifetime = 24;
    settings->inertia = 0.02f;
    settings->capacity = 2.0f;
    settings->minSlope = 0.001f;
    settings->erodeRate = 0.04f;
    settings->depositRate = 0.04f;
    settings->evaporate = 0.10f;
    settings->maxStep = 1.0f;
    settings->smoothPasses = 8;
    settings->rockThreshold = 0.42f;
}

static unsigned int TerrainRngNext(unsigned int *state) {
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

static float TerrainRng01(unsigned int *state) {
    return (float)(TerrainRngNext(state) >> 8) * (1.0f / 16777216.0f);
}

static int TerrainHash(int x, int y, int seed) {
    int h = x * 374761393 + y * 668265263 + seed * 362437;
    h = (h ^ (h >> 13)) * 1274126177;
    return h & 1023;
}

static float TerrainSmoothstep(float t) {
    return t * t * (3.0f - 2.0f * t);
}

static float TerrainGradient(int hash, float x, float y) {
    switch (hash & 3) {
        case 0: return x + y;
        case 1: return -x + y;
        case 2: return x - y;
        default: return -x - y;
    }
}

static float TerrainPerlin(float x, float y, int seed) {
    int X = (int)floorf(x);
    int Y = (int)floorf(y);
    float xf = x - floorf(x);
    float yf = y - floorf(y);

    int h00 = TerrainHash(X, Y, seed);
    int h10 = TerrainHash(X + 1, Y, seed);
    int h01 = TerrainHash(X, Y + 1, seed);
    int h11 = TerrainHash(X + 1, Y + 1, seed);

    float u = TerrainSmoothstep(xf);
    float v = TerrainSmoothstep(yf);

    float n00 = TerrainGradient(h00, xf, yf);
    float n10 = TerrainGradient(h10, xf - 1.0f, yf);
    float n01 = TerrainGradient(h01, xf, yf - 1.0f);
    float n11 = TerrainGradient(h11, xf - 1.0f, yf - 1.0f);

    return Lerp(Lerp(n00, n10, u), Lerp(n01, n11, u), v);
}

static void NormalizeTerrainMap(float *map, int count) {
    float minValue = FLT_MAX;
    float maxValue = -FLT_MAX;
    for (int i = 0; i < count; i++) {
        if (map[i] < minValue) minValue = map[i];
        if (map[i] > maxValue) maxValue = map[i];
    }

    float span = fmaxf(maxValue - minValue, 0.0001f);
    for (int i = 0; i < count; i++) {
        map[i] = Clamp((map[i] - minValue) / span, 0.0f, 1.0f);
    }
}

static void GenerateNoiseHeightmap(float *map, const TerrainGenSettings *settings) {
    unsigned int rng = (unsigned int)settings->seed;
    float offsetX = TerrainRng01(&rng) * 10000.0f;
    float offsetZ = TerrainRng01(&rng) * 10000.0f;
    int count = TERRAIN_GEN_SIZE * TERRAIN_GEN_SIZE;

    for (int z = 0; z < TERRAIN_GEN_SIZE; z++) {
        for (int x = 0; x < TERRAIN_GEN_SIZE; x++) {
            float noise = 0.0f;
            float frequency = settings->frequency * settings->lacunarity;
            float amplitude = settings->amplitude;
            float totalAmplitude = 0.0f;

            for (int octave = 0; octave < settings->octaves; octave++) {
                float nx = ((float)x + offsetX) * frequency;
                float nz = ((float)z + offsetZ) * frequency;
                noise += TerrainPerlin(nx, nz, settings->seed + octave * 101) * amplitude;
                totalAmplitude += amplitude;
                amplitude *= settings->persistence;
                frequency *= settings->lacunarity;
            }

            int index = TerrainGenIndex(x, z);
            map[index] = (totalAmplitude > 0.0f) ? noise / totalAmplitude : 0.0f;
            map[index] = (map[index] + 1.0f) * 0.5f;
        }
    }

    NormalizeTerrainMap(map, count);

    for (int i = 0; i < count; i++) {
        map[i] = powf(Clamp(map[i], 0.0f, 1.0f), settings->heightPower);
    }

    NormalizeTerrainMap(map, count);
}

static void ApplyHydroErosionToMap(float *map, const TerrainGenSettings *settings) {
    unsigned int rng = (unsigned int)(settings->seed * 9781 + 17);

    for (int drop = 0; drop < settings->droplets; drop++) {
        float x = TerrainRng01(&rng) * (float)(TERRAIN_GEN_SIZE - 2) + 0.5f;
        float z = TerrainRng01(&rng) * (float)(TERRAIN_GEN_SIZE - 2) + 0.5f;
        float dirX = 0.0f;
        float dirZ = 0.0f;
        float speed = 1.0f;
        float water = 1.0f;
        float sediment = 0.0f;

        for (int life = 0; life < settings->lifetime; life++) {
            int xi = (int)x;
            int zi = (int)z;
            if (xi < 0 || xi >= TERRAIN_GEN_SIZE - 1 || zi < 0 || zi >= TERRAIN_GEN_SIZE - 1) break;

            float fx = x - (float)xi;
            float fz = z - (float)zi;
            float h00 = map[TerrainGenIndex(xi, zi)];
            float h10 = map[TerrainGenIndex(xi + 1, zi)];
            float h01 = map[TerrainGenIndex(xi, zi + 1)];
            float h11 = map[TerrainGenIndex(xi + 1, zi + 1)];
            float height = h00 * (1.0f - fx) * (1.0f - fz) +
                           h10 * fx * (1.0f - fz) +
                           h01 * (1.0f - fx) * fz +
                           h11 * fx * fz;
            float gradX = (h10 - h00) * (1.0f - fz) + (h11 - h01) * fz;
            float gradZ = (h01 - h00) * (1.0f - fx) + (h11 - h10) * fx;

            dirX = dirX * settings->inertia - gradX * (1.0f - settings->inertia);
            dirZ = dirZ * settings->inertia - gradZ * (1.0f - settings->inertia);
            float len = sqrtf(dirX * dirX + dirZ * dirZ);
            if (len > 0.00001f) {
                dirX /= len;
                dirZ /= len;
            } else {
                dirX = (TerrainRng01(&rng) - 0.5f) * 2.0f;
                dirZ = (TerrainRng01(&rng) - 0.5f) * 2.0f;
            }

            x += dirX;
            z += dirZ;
            if (x < 0.0f || x >= TERRAIN_GEN_SIZE - 1 || z < 0.0f || z >= TERRAIN_GEN_SIZE - 1) break;

            xi = (int)x;
            zi = (int)z;
            fx = x - (float)xi;
            fz = z - (float)zi;
            float nh00 = map[TerrainGenIndex(xi, zi)];
            float nh10 = map[TerrainGenIndex(xi + 1, zi)];
            float nh01 = map[TerrainGenIndex(xi, zi + 1)];
            float nh11 = map[TerrainGenIndex(xi + 1, zi + 1)];
            float newHeight = nh00 * (1.0f - fx) * (1.0f - fz) +
                              nh10 * fx * (1.0f - fz) +
                              nh01 * (1.0f - fx) * fz +
                              nh11 * fx * fz;
            float delta = newHeight - height;

            float capacity = fmaxf(-delta * speed * water * settings->capacity, settings->minSlope);
            if (sediment > capacity || delta > 0.0f) {
                float deposit = (delta > 0.0f) ? fminf(sediment, delta) : (sediment - capacity) * settings->depositRate;
                deposit = fminf(deposit, settings->maxStep);
                sediment -= deposit;

                map[TerrainGenIndex(xi, zi)] = Clamp(map[TerrainGenIndex(xi, zi)] + deposit * (1.0f - fx) * (1.0f - fz), 0.0f, 1.0f);
                map[TerrainGenIndex(xi + 1, zi)] = Clamp(map[TerrainGenIndex(xi + 1, zi)] + deposit * fx * (1.0f - fz), 0.0f, 1.0f);
                map[TerrainGenIndex(xi, zi + 1)] = Clamp(map[TerrainGenIndex(xi, zi + 1)] + deposit * (1.0f - fx) * fz, 0.0f, 1.0f);
                map[TerrainGenIndex(xi + 1, zi + 1)] = Clamp(map[TerrainGenIndex(xi + 1, zi + 1)] + deposit * fx * fz, 0.0f, 1.0f);
            } else {
                float erode = fminf((capacity - sediment) * settings->erodeRate, -delta);
                erode = fminf(erode, settings->maxStep);

                for (int ox = 0; ox <= 1; ox++) {
                    for (int oz = 0; oz <= 1; oz++) {
                        float weight = ((ox == 0) ? (1.0f - fx) : fx) * ((oz == 0) ? (1.0f - fz) : fz);
                        int index = TerrainGenIndex(xi + ox, zi + oz);
                        float deltaCell = fminf(map[index], erode * weight);
                        map[index] = Clamp(map[index] - deltaCell, 0.0f, 1.0f);
                        sediment += deltaCell;
                    }
                }
            }

            speed = sqrtf(fmaxf(speed * speed + fabsf(delta) * 0.1f, 0.0f));
            water *= (1.0f - settings->evaporate);
            if (water < 0.01f) break;
        }
    }
}

static void SmoothTerrainMap(float *map, int passes) {
    int count = TERRAIN_GEN_SIZE * TERRAIN_GEN_SIZE;
    float *scratch = (float *)malloc((size_t)count * sizeof(float));
    if (scratch == NULL) return;

    for (int pass = 0; pass < passes; pass++) {
        memcpy(scratch, map, (size_t)count * sizeof(float));
        for (int z = 1; z < TERRAIN_GEN_SIZE - 1; z++) {
            for (int x = 1; x < TERRAIN_GEN_SIZE - 1; x++) {
                float sum = 0.0f;
                for (int dz = -1; dz <= 1; dz++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        sum += scratch[TerrainGenIndex(x + dx, z + dz)];
                    }
                }
                map[TerrainGenIndex(x, z)] = sum / 9.0f;
            }
        }
    }

    free(scratch);
}

static void FillTerrainPits(float *map) {
    const float epsilon = 1e-5f;
    for (int pass = 0; pass < 3; pass++) {
        for (int z = 1; z < TERRAIN_GEN_SIZE - 1; z++) {
            for (int x = 1; x < TERRAIN_GEN_SIZE - 1; x++) {
                float h = map[TerrainGenIndex(x, z)];
                float localMin = h;
                for (int dz = -1; dz <= 1; dz++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        float neighbor = map[TerrainGenIndex(x + dx, z + dz)];
                        if (neighbor < localMin) localMin = neighbor;
                    }
                }
                if (h < localMin - epsilon) {
                    map[TerrainGenIndex(x, z)] = localMin;
                }
            }
        }
    }
}

bool GenerateProceduralTerrain(TerrainGrid *terrain, const TerrainGenSettings *settings) {
    int count = TERRAIN_GEN_SIZE * TERRAIN_GEN_SIZE;
    float *map = (float *)malloc((size_t)count * sizeof(float));
    terrain->width = TERRAIN_GEN_SIZE;
    terrain->height = TERRAIN_GEN_SIZE;
    terrain->terrainY = (float *)calloc((size_t)count, sizeof(float));
    terrain->terrainMeters = (float *)calloc((size_t)count, sizeof(float));
    terrain->terrainDx = (float *)calloc((size_t)count, sizeof(float));
    terrain->terrainDz = (float *)calloc((size_t)count, sizeof(float));
    terrain->terrainSlope = (float *)calloc((size_t)count, sizeof(float));

    if (map == NULL || !terrain->terrainY || !terrain->terrainMeters || !terrain->terrainDx ||
        !terrain->terrainDz || !terrain->terrainSlope) {
        free(map);
        FreeTerrain(terrain);
        return false;
    }

    GenerateNoiseHeightmap(map, settings);
    ApplyHydroErosionToMap(map, settings);
    SmoothTerrainMap(map, settings->smoothPasses);
    FillTerrainPits(map);
    NormalizeTerrainMap(map, count);

    terrain->minTerrainY = FLT_MAX;
    terrain->maxTerrainY = -FLT_MAX;
    terrain->minTerrainMeters = FLT_MAX;
    terrain->maxTerrainMeters = -FLT_MAX;

    for (int z = 0; z < TERRAIN_GEN_SIZE; z++) {
        for (int x = 0; x < TERRAIN_GEN_SIZE; x++) {
            int index = TerrainGenIndex(x, z);
            float worldHeight = map[index] * TERRAIN_GEN_HEIGHT_WORLD;
            terrain->terrainY[index] = worldHeight;
            terrain->terrainMeters[index] = worldHeight * OBJ_VERTICAL_METERS;

            if (terrain->terrainY[index] < terrain->minTerrainY) terrain->minTerrainY = terrain->terrainY[index];
            if (terrain->terrainY[index] > terrain->maxTerrainY) terrain->maxTerrainY = terrain->terrainY[index];
            if (terrain->terrainMeters[index] < terrain->minTerrainMeters) terrain->minTerrainMeters = terrain->terrainMeters[index];
            if (terrain->terrainMeters[index] > terrain->maxTerrainMeters) terrain->maxTerrainMeters = terrain->terrainMeters[index];
        }
    }

    free(map);
    ComputeTerrainDerivatives(terrain);
    return true;
}

static float TerrainSmoothRange(float edge0, float edge1, float value) {
    if (fabsf(edge1 - edge0) <= 0.00001f) return (value >= edge1) ? 1.0f : 0.0f;
    float t = Clamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return TerrainSmoothstep(t);
}

static Color TerrainColor(float heightNorm, float slope, float normalY, float shade, float rockThreshold, float worldX, float worldZ, int seed) {
    Color cliffColor = (Color) { 56, 51, 51, 255 };
    Color dirtColor = (Color) { 153, 128, 102, 255 };
    Color grassColor1 = (Color) { 38, 76, 25, 255 };
    Color grassColor2 = (Color) { 102, 128, 51, 255 };
    Color sandColor = (Color) { 204, 179, 153, 255 };

    float breakup = Clamp(0.5f + 0.5f * TerrainPerlin(worldX * 0.045f, worldZ * 0.045f, seed + 913), 0.0f, 1.0f);
    float breakupFine = Clamp(0.5f + 0.5f * TerrainPerlin(worldX * 0.13f + 31.0f, worldZ * 0.13f - 17.0f, seed + 1777), 0.0f, 1.0f);
    float cliffMask = TerrainSmoothRange(rockThreshold * 0.92f, rockThreshold + 0.10f, slope);
    float shoreMask = 0.0f;
    float grassMask = TerrainSmoothRange(0.05f, 0.28f, heightNorm + breakup * 0.04f) *
                      (1.0f - TerrainSmoothRange(0.66f, 0.94f, heightNorm)) *
                      TerrainSmoothRange(0.78f, 0.93f, normalY + breakup * 0.03f);
    float drainageMask = TerrainSmoothRange(0.88f, 1.0f, breakupFine) *
                         TerrainSmoothRange(0.18f, 0.68f, heightNorm) *
                         (1.0f - cliffMask) * 0.12f;

    Color grassMix = LerpColor(grassColor1, grassColor2, TerrainSmoothRange(0.24f, 0.78f, heightNorm + breakupFine * 0.25f));
    Color base = LerpColor(cliffColor, dirtColor, 1.0f - cliffMask);
    base = LerpColor(base, sandColor, shoreMask * (1.0f - cliffMask));
    base = LerpColor(base, grassMix, grassMask);
    base = LerpColor(base, (Color) { 160, 156, 145, 255 }, drainageMask * 0.10f);
    base = LerpColor(base, (Color) { 59, 56, 54, 255 }, cliffMask * 0.35f);

    float skyLight = 0.16f + 0.22f * Clamp(normalY, 0.0f, 1.0f);
    float sunLight = 0.22f + 0.78f * shade;
    float bounce = 0.04f + 0.10f * (1.0f - cliffMask) * (0.3f + 0.7f * heightNorm);

    base.r = (unsigned char)Clamp((float)base.r * (skyLight * 0.60f + sunLight * 1.00f + bounce * 0.80f), 0.0f, 255.0f);
    base.g = (unsigned char)Clamp((float)base.g * (skyLight * 0.78f + sunLight * 0.98f + bounce * 0.74f), 0.0f, 255.0f);
    base.b = (unsigned char)Clamp((float)base.b * (skyLight * 1.08f + sunLight * 0.90f + bounce * 0.62f), 0.0f, 255.0f);
    return base;
}

static void ConfigureTerrainShader(Shader *shader, const TerrainGrid *terrain, const TerrainGenSettings *settings) {
    if (shader == NULL || shader->id == 0) return;

    shader->locs[SHADER_LOC_MAP_ALBEDO] = GetShaderLocation(*shader, "texture0");
    int minLoc = GetShaderLocation(*shader, "uMinHeight");
    int maxLoc = GetShaderLocation(*shader, "uMaxHeight");
    int rockLoc = GetShaderLocation(*shader, "uRockThreshold");
    int alphaLoc = GetShaderLocation(*shader, "uAlpha");
    int terrainSizeLoc = GetShaderLocation(*shader, "uTerrainSize");
    int texelSizeLoc = GetShaderLocation(*shader, "uTexelSize");

    if (minLoc >= 0) SetShaderValue(*shader, minLoc, &terrain->minTerrainY, SHADER_UNIFORM_FLOAT);
    if (maxLoc >= 0) SetShaderValue(*shader, maxLoc, &terrain->maxTerrainY, SHADER_UNIFORM_FLOAT);
    if (rockLoc >= 0) {
        float rockThreshold = (settings != NULL) ? settings->rockThreshold : 0.42f;
        SetShaderValue(*shader, rockLoc, &rockThreshold, SHADER_UNIFORM_FLOAT);
    }
    if (terrainSizeLoc >= 0) {
        float terrainSize[2] = { (float)(terrain->width - 1), (float)(terrain->height - 1) };
        SetShaderValue(*shader, terrainSizeLoc, terrainSize, SHADER_UNIFORM_VEC2);
    }
    if (texelSizeLoc >= 0) {
        float texelSize[2] = { 1.0f / (float)terrain->width, 1.0f / (float)terrain->height };
        SetShaderValue(*shader, texelSizeLoc, texelSize, SHADER_UNIFORM_VEC2);
    }
    if (alphaLoc >= 0) {
        float alpha = 1.0f;
        SetShaderValue(*shader, alphaLoc, &alpha, SHADER_UNIFORM_FLOAT);
    }
}

static Texture2D BuildTerrainHeightTexture(const TerrainGrid *terrain) {
    int pixelCount = terrain->width * terrain->height;
    Color *pixels = (Color *)MemAlloc((size_t)pixelCount * sizeof(Color));
    if (pixels == NULL) return (Texture2D) { 0 };

    float span = fmaxf(terrain->maxTerrainY - terrain->minTerrainY, 0.0001f);
    for (int i = 0; i < pixelCount; i++) {
        float normalized = Clamp((terrain->terrainY[i] - terrain->minTerrainY) / span, 0.0f, 1.0f);
        unsigned int encoded = (unsigned int)lroundf(normalized * 65535.0f);
        pixels[i] = (Color) {
            (unsigned char)((encoded >> 8) & 0xFF),
            (unsigned char)(encoded & 0xFF),
            0,
            255
        };
    }

    Image image = {
        .data = pixels,
        .width = terrain->width,
        .height = terrain->height,
        .mipmaps = 1,
        .format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8
    };
    Texture2D texture = LoadTextureFromImage(image);
    MemFree(pixels);
    return texture;
}

static Color TerrainWallColor(float heightNorm, float depthT) {
    Color cliffDark = (Color) { 43, 39, 38, 255 };
    Color cliffWarm = (Color) { 86, 74, 62, 255 };
    Color rock = LerpColor(cliffDark, cliffWarm, Clamp(heightNorm * 0.55f + 0.10f, 0.0f, 1.0f));
    return LerpColor(rock, (Color) { 23, 21, 22, 255 }, Clamp(depthT, 0.0f, 1.0f));
}

static void AppendWallQuad(Vector3 *vertices, Vector3 *normals, Color *colors, int *indices,
                           int *vertexCursor, int *indexCursor,
                           Vector3 v0, Vector3 v1, Vector3 v2, Vector3 v3, Vector3 normal,
                           Color c0, Color c1, Color c2, Color c3) {
    int base = *vertexCursor;
    vertices[base + 0] = v0;
    vertices[base + 1] = v1;
    vertices[base + 2] = v2;
    vertices[base + 3] = v3;
    normals[base + 0] = normal;
    normals[base + 1] = normal;
    normals[base + 2] = normal;
    normals[base + 3] = normal;
    colors[base + 0] = c0;
    colors[base + 1] = c1;
    colors[base + 2] = c2;
    colors[base + 3] = c3;

    indices[*indexCursor + 0] = base + 0;
    indices[*indexCursor + 1] = base + 1;
    indices[*indexCursor + 2] = base + 2;
    indices[*indexCursor + 3] = base + 0;
    indices[*indexCursor + 4] = base + 2;
    indices[*indexCursor + 5] = base + 3;

    *vertexCursor += 4;
    *indexCursor += 6;
}

Model BuildTerrainModel(const TerrainGrid *terrain, const TerrainGenSettings *settings) {
    const int vertexCount = terrain->width * terrain->height;
    const int indexCount = (terrain->width - 1) * (terrain->height - 1) * 6;
    Vector3 *vertices = (Vector3 *)MemAlloc((size_t)vertexCount * sizeof(Vector3));
    Vector3 *normals = (Vector3 *)MemAlloc((size_t)vertexCount * sizeof(Vector3));
    Color *colors = (Color *)MemAlloc((size_t)vertexCount * sizeof(Color));
    int *indices = (int *)MemAlloc((size_t)indexCount * sizeof(int));

    if (!vertices || !normals || !colors || !indices || vertexCount > 65536) {
        if (vertices) MemFree(vertices);
        if (normals) MemFree(normals);
        if (colors) MemFree(colors);
        if (indices) MemFree(indices);
        return (Model) { 0 };
    }

    for (int z = 0; z < terrain->height; z++) {
        for (int x = 0; x < terrain->width; x++) {
            int i = TerrainIndex(terrain, x, z);
            vertices[i] = (Vector3) { (float)x, terrain->terrainY[i], (float)z };
            normals[i] = (Vector3) { 0.0f, 0.0f, 0.0f };
        }
    }

    int cursor = 0;
    for (int z = 0; z < terrain->height - 1; z++) {
        for (int x = 0; x < terrain->width - 1; x++) {
            int i0 = TerrainIndex(terrain, x, z);
            int i1 = TerrainIndex(terrain, x + 1, z);
            int i2 = TerrainIndex(terrain, x, z + 1);
            int i3 = TerrainIndex(terrain, x + 1, z + 1);
            indices[cursor++] = i0; indices[cursor++] = i2; indices[cursor++] = i1;
            indices[cursor++] = i1; indices[cursor++] = i2; indices[cursor++] = i3;
        }
    }

    for (int i = 0; i < indexCount; i += 3) {
        int i0 = indices[i];
        int i1 = indices[i + 1];
        int i2 = indices[i + 2];
        Vector3 edge1 = Vector3Subtract(vertices[i1], vertices[i0]);
        Vector3 edge2 = Vector3Subtract(vertices[i2], vertices[i0]);
        Vector3 n = Vector3Normalize(Vector3CrossProduct(edge1, edge2));
        normals[i0] = Vector3Add(normals[i0], n);
        normals[i1] = Vector3Add(normals[i1], n);
        normals[i2] = Vector3Add(normals[i2], n);
    }

    const Vector3 lightDir = Vector3Normalize((Vector3) { 0.35f, 1.0f, 0.45f });
    for (int i = 0; i < vertexCount; i++) {
        normals[i] = Vector3Normalize(normals[i]);
        float normalY = Clamp(Vector3DotProduct(normals[i], (Vector3) { 0.0f, 1.0f, 0.0f }), 0.0f, 1.0f);
        float slope = 1.0f - normalY;
        float shade = Clamp(Vector3DotProduct(normals[i], lightDir), 0.0f, 1.0f);
        float hNorm = NormalizeRange(vertices[i].y, terrain->minTerrainY, terrain->maxTerrainY);
        float rockThreshold = (settings != NULL) ? settings->rockThreshold : 0.58f;
        int seed = (settings != NULL) ? settings->seed : 1337;
        colors[i] = TerrainColor(hNorm, slope, normalY, shade, rockThreshold, vertices[i].x, vertices[i].z, seed);
    }

    Mesh mesh = { 0 };
    mesh.vertexCount = vertexCount;
    mesh.triangleCount = indexCount / 3;
    mesh.vertices = (float *)MemAlloc((size_t)vertexCount * 3 * sizeof(float));
    mesh.normals = (float *)MemAlloc((size_t)vertexCount * 3 * sizeof(float));
    mesh.colors = (unsigned char *)MemAlloc((size_t)vertexCount * 4 * sizeof(unsigned char));
    mesh.indices = (unsigned short *)MemAlloc((size_t)indexCount * sizeof(unsigned short));

    if (!mesh.vertices || !mesh.normals || !mesh.colors || !mesh.indices) {
        if (mesh.vertices) MemFree(mesh.vertices);
        if (mesh.normals) MemFree(mesh.normals);
        if (mesh.colors) MemFree(mesh.colors);
        if (mesh.indices) MemFree(mesh.indices);
        MemFree(vertices);
        MemFree(normals);
        MemFree(colors);
        MemFree(indices);
        return (Model) { 0 };
    }

    for (int i = 0; i < vertexCount; i++) {
        mesh.vertices[i * 3 + 0] = vertices[i].x;
        mesh.vertices[i * 3 + 1] = vertices[i].y;
        mesh.vertices[i * 3 + 2] = vertices[i].z;
        mesh.normals[i * 3 + 0] = normals[i].x;
        mesh.normals[i * 3 + 1] = normals[i].y;
        mesh.normals[i * 3 + 2] = normals[i].z;
        mesh.colors[i * 4 + 0] = colors[i].r;
        mesh.colors[i * 4 + 1] = colors[i].g;
        mesh.colors[i * 4 + 2] = colors[i].b;
        mesh.colors[i * 4 + 3] = colors[i].a;
    }
    for (int i = 0; i < indexCount; i++) mesh.indices[i] = (unsigned short)indices[i];

    UploadMesh(&mesh, true);

    MemFree(vertices);
    MemFree(normals);
    MemFree(colors);
    MemFree(indices);
    Model model = LoadModelFromMesh(mesh);
    if (model.meshCount > 0) {
        Texture2D heightTexture = BuildTerrainHeightTexture(terrain);
        if (heightTexture.id != 0) {
            model.materials[0].maps[MATERIAL_MAP_ALBEDO].texture = heightTexture;
        }
        Shader shader = LoadShaderFromMemory(kTerrainVertexShader, kTerrainFragmentShader);
        if (shader.id != 0) {
            ConfigureTerrainShader(&shader, terrain, settings);
            model.materials[0].shader = shader;
        }
    }
    return model;
}

Model BuildTerrainWallModel(const TerrainGrid *terrain, const TerrainGenSettings *settings) {
    int segmentCount = (terrain->width - 1) * 2 + (terrain->height - 1) * 2;
    int vertexCount = segmentCount * 4;
    int indexCount = segmentCount * 6;
    Vector3 *vertices = (Vector3 *)MemAlloc((size_t)vertexCount * sizeof(Vector3));
    Vector3 *normals = (Vector3 *)MemAlloc((size_t)vertexCount * sizeof(Vector3));
    Color *colors = (Color *)MemAlloc((size_t)vertexCount * sizeof(Color));
    int *indices = (int *)MemAlloc((size_t)indexCount * sizeof(int));

    if (!vertices || !normals || !colors || !indices || vertexCount > 65536) {
        if (vertices) MemFree(vertices);
        if (normals) MemFree(normals);
        if (colors) MemFree(colors);
        if (indices) MemFree(indices);
        return (Model) { 0 };
    }

    float wallBottomY = terrain->minTerrainY - fmaxf(36.0f, (terrain->maxTerrainY - terrain->minTerrainY) * 0.85f);
    int vCursor = 0;
    int iCursor = 0;

    for (int x = 0; x < terrain->width - 1; x++) {
        int i0 = TerrainIndex(terrain, x, 0);
        int i1 = TerrainIndex(terrain, x + 1, 0);
        float h0 = terrain->terrainY[i0];
        float h1 = terrain->terrainY[i1];
        Color top0 = TerrainWallColor(NormalizeRange(h0, terrain->minTerrainY, terrain->maxTerrainY), 0.05f);
        Color top1 = TerrainWallColor(NormalizeRange(h1, terrain->minTerrainY, terrain->maxTerrainY), 0.05f);
        Color bottom0 = TerrainWallColor(NormalizeRange(h0, terrain->minTerrainY, terrain->maxTerrainY), 1.0f);
        Color bottom1 = TerrainWallColor(NormalizeRange(h1, terrain->minTerrainY, terrain->maxTerrainY), 1.0f);
        AppendWallQuad(vertices, normals, colors, indices, &vCursor, &iCursor,
                       (Vector3) { (float)x, h0, 0.0f },
                       (Vector3) { (float)(x + 1), h1, 0.0f },
                       (Vector3) { (float)(x + 1), wallBottomY, 0.0f },
                       (Vector3) { (float)x, wallBottomY, 0.0f },
                       (Vector3) { 0.0f, 0.0f, -1.0f },
                       top0, top1, bottom1, bottom0);
    }

    for (int z = 0; z < terrain->height - 1; z++) {
        int i0 = TerrainIndex(terrain, terrain->width - 1, z);
        int i1 = TerrainIndex(terrain, terrain->width - 1, z + 1);
        float h0 = terrain->terrainY[i0];
        float h1 = terrain->terrainY[i1];
        Color top0 = TerrainWallColor(NormalizeRange(h0, terrain->minTerrainY, terrain->maxTerrainY), 0.05f);
        Color top1 = TerrainWallColor(NormalizeRange(h1, terrain->minTerrainY, terrain->maxTerrainY), 0.05f);
        Color bottom0 = TerrainWallColor(NormalizeRange(h0, terrain->minTerrainY, terrain->maxTerrainY), 1.0f);
        Color bottom1 = TerrainWallColor(NormalizeRange(h1, terrain->minTerrainY, terrain->maxTerrainY), 1.0f);
        AppendWallQuad(vertices, normals, colors, indices, &vCursor, &iCursor,
                       (Vector3) { (float)(terrain->width - 1), h0, (float)z },
                       (Vector3) { (float)(terrain->width - 1), h1, (float)(z + 1) },
                       (Vector3) { (float)(terrain->width - 1), wallBottomY, (float)(z + 1) },
                       (Vector3) { (float)(terrain->width - 1), wallBottomY, (float)z },
                       (Vector3) { 1.0f, 0.0f, 0.0f },
                       top0, top1, bottom1, bottom0);
    }

    for (int x = 0; x < terrain->width - 1; x++) {
        int i0 = TerrainIndex(terrain, x, terrain->height - 1);
        int i1 = TerrainIndex(terrain, x + 1, terrain->height - 1);
        float h0 = terrain->terrainY[i0];
        float h1 = terrain->terrainY[i1];
        Color top0 = TerrainWallColor(NormalizeRange(h0, terrain->minTerrainY, terrain->maxTerrainY), 0.05f);
        Color top1 = TerrainWallColor(NormalizeRange(h1, terrain->minTerrainY, terrain->maxTerrainY), 0.05f);
        Color bottom0 = TerrainWallColor(NormalizeRange(h0, terrain->minTerrainY, terrain->maxTerrainY), 1.0f);
        Color bottom1 = TerrainWallColor(NormalizeRange(h1, terrain->minTerrainY, terrain->maxTerrainY), 1.0f);
        AppendWallQuad(vertices, normals, colors, indices, &vCursor, &iCursor,
                       (Vector3) { (float)x, h0, (float)(terrain->height - 1) },
                       (Vector3) { (float)x, wallBottomY, (float)(terrain->height - 1) },
                       (Vector3) { (float)(x + 1), wallBottomY, (float)(terrain->height - 1) },
                       (Vector3) { (float)(x + 1), h1, (float)(terrain->height - 1) },
                       (Vector3) { 0.0f, 0.0f, 1.0f },
                       top0, bottom0, bottom1, top1);
    }

    for (int z = 0; z < terrain->height - 1; z++) {
        int i0 = TerrainIndex(terrain, 0, z);
        int i1 = TerrainIndex(terrain, 0, z + 1);
        float h0 = terrain->terrainY[i0];
        float h1 = terrain->terrainY[i1];
        Color top0 = TerrainWallColor(NormalizeRange(h0, terrain->minTerrainY, terrain->maxTerrainY), 0.05f);
        Color top1 = TerrainWallColor(NormalizeRange(h1, terrain->minTerrainY, terrain->maxTerrainY), 0.05f);
        Color bottom0 = TerrainWallColor(NormalizeRange(h0, terrain->minTerrainY, terrain->maxTerrainY), 1.0f);
        Color bottom1 = TerrainWallColor(NormalizeRange(h1, terrain->minTerrainY, terrain->maxTerrainY), 1.0f);
        AppendWallQuad(vertices, normals, colors, indices, &vCursor, &iCursor,
                       (Vector3) { 0.0f, h0, (float)z },
                       (Vector3) { 0.0f, wallBottomY, (float)z },
                       (Vector3) { 0.0f, wallBottomY, (float)(z + 1) },
                       (Vector3) { 0.0f, h1, (float)(z + 1) },
                       (Vector3) { -1.0f, 0.0f, 0.0f },
                       top0, bottom0, bottom1, top1);
    }

    Mesh mesh = { 0 };
    mesh.vertexCount = vCursor;
    mesh.triangleCount = iCursor / 3;
    mesh.vertices = (float *)MemAlloc((size_t)vCursor * 3 * sizeof(float));
    mesh.normals = (float *)MemAlloc((size_t)vCursor * 3 * sizeof(float));
    mesh.colors = (unsigned char *)MemAlloc((size_t)vCursor * 4 * sizeof(unsigned char));
    mesh.indices = (unsigned short *)MemAlloc((size_t)iCursor * sizeof(unsigned short));

    if (!mesh.vertices || !mesh.normals || !mesh.colors || !mesh.indices) {
        if (mesh.vertices) MemFree(mesh.vertices);
        if (mesh.normals) MemFree(mesh.normals);
        if (mesh.colors) MemFree(mesh.colors);
        if (mesh.indices) MemFree(mesh.indices);
        MemFree(vertices);
        MemFree(normals);
        MemFree(colors);
        MemFree(indices);
        return (Model) { 0 };
    }

    for (int i = 0; i < vCursor; i++) {
        mesh.vertices[i * 3 + 0] = vertices[i].x;
        mesh.vertices[i * 3 + 1] = vertices[i].y;
        mesh.vertices[i * 3 + 2] = vertices[i].z;
        mesh.normals[i * 3 + 0] = normals[i].x;
        mesh.normals[i * 3 + 1] = normals[i].y;
        mesh.normals[i * 3 + 2] = normals[i].z;
        mesh.colors[i * 4 + 0] = colors[i].r;
        mesh.colors[i * 4 + 1] = colors[i].g;
        mesh.colors[i * 4 + 2] = colors[i].b;
        mesh.colors[i * 4 + 3] = colors[i].a;
    }
    for (int i = 0; i < iCursor; i++) mesh.indices[i] = (unsigned short)indices[i];

    UploadMesh(&mesh, true);

    MemFree(vertices);
    MemFree(normals);
    MemFree(colors);
    MemFree(indices);

    Model model = LoadModelFromMesh(mesh);
    if (model.meshCount > 0) {
        Texture2D heightTexture = BuildTerrainHeightTexture(terrain);
        if (heightTexture.id != 0) {
            model.materials[0].maps[MATERIAL_MAP_ALBEDO].texture = heightTexture;
        }
        Shader shader = LoadShaderFromMemory(kTerrainVertexShader, kTerrainFragmentShader);
        if (shader.id != 0) {
            ConfigureTerrainShader(&shader, terrain, settings);
            model.materials[0].shader = shader;
        }
    }
    return model;
}

void Terrain_UpdateMaterial(Model *model, const TerrainGrid *terrain, const TerrainGenSettings *settings, Vector3 lightDir, Vector3 cameraPos, float alpha) {
    (void)terrain;
    (void)settings;
    if (model == NULL || model->meshCount <= 0) return;

    Shader shader = model->materials[0].shader;
    if (shader.id == 0) return;

    int lightLoc = GetShaderLocation(shader, "uLightDir");
    int cameraLoc = GetShaderLocation(shader, "uCameraPos");
    int alphaLoc = GetShaderLocation(shader, "uAlpha");

    if (lightLoc >= 0) SetShaderValue(shader, lightLoc, &lightDir.x, SHADER_UNIFORM_VEC3);
    if (cameraLoc >= 0) SetShaderValue(shader, cameraLoc, &cameraPos.x, SHADER_UNIFORM_VEC3);
    if (alphaLoc >= 0) SetShaderValue(shader, alphaLoc, &alpha, SHADER_UNIFORM_FLOAT);
}
