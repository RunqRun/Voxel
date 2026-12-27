package net.minecraft.world.level.levelgen;

import io.papermc.paper.world.worldgen.OptionallyFlatBedrockCondition;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderSet;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.level.WorldGenRegion;
import net.minecraft.util.Mth;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.CarverOutput;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.densityfunction.ScopedDensityBuffer;
import net.minecraft.world.level.levelgen.material.MaterialSystem;
import net.minecraft.world.level.levelgen.material.condition.AbovePreliminarySurfaceCondition;
import net.minecraft.world.level.levelgen.material.condition.BiomeCondition;
import net.minecraft.world.level.levelgen.material.condition.HoleCondition;
import net.minecraft.world.level.levelgen.material.condition.MaterialCondition;
import net.minecraft.world.level.levelgen.material.condition.NoiseThresholdCondition;
import net.minecraft.world.level.levelgen.material.condition.NotCondition;
import net.minecraft.world.level.levelgen.material.condition.SteepCondition;
import net.minecraft.world.level.levelgen.material.condition.StoneDepthCondition;
import net.minecraft.world.level.levelgen.material.condition.TemperatureCondition;
import net.minecraft.world.level.levelgen.material.condition.VerticalGradientCondition;
import net.minecraft.world.level.levelgen.material.condition.WaterCondition;
import net.minecraft.world.level.levelgen.material.condition.YCondition;
import net.minecraft.world.level.levelgen.material.rule.BandlandsRule;
import net.minecraft.world.level.levelgen.material.rule.BlockRule;
import net.minecraft.world.level.levelgen.material.rule.ConditionRule;
import net.minecraft.world.level.levelgen.material.rule.MaterialRule;
import net.minecraft.world.level.levelgen.material.rule.OreVeinRule;
import net.minecraft.world.level.levelgen.material.rule.SequenceRule;
import net.minecraft.world.level.levelgen.placement.CaveSurface;
import net.minecraft.world.level.levelgen.synth.Noise;

/**
 * Turns a world's material rules into the OpenCL kernel "surface", which does the same as MaterialSystem.buildSurface: one work item
 * walks down one column and replaces the default block. It runs right after the terrain, on the same buffer. Kernel "carve" follows, see
 * GpuCarvers: it needs the rules again for the ground below a cave that breaks through grass.
 */
final class GpuSurface {
    /** What one chunk needs. carvers walks along the caves and canyons near the chunk and reports them. region can already read the biomes of the neighbours. */
    record Input(WorldGenRegion region, WorldGenerationContext context, Set<Holder<Biome>> possibleBiomes, ChunkAccess chunk, NoiseChunk noiseChunk,
        MaterialSystem system, Consumer<CarverOutput> carvers) {
        /** What MaterialRuleContext.getMinSurfaceLevel starts from, x fastest. */
        void surfaceLevels(final IntBuffer out) {
            DensityVolume chunk = this.noiseChunk.volume();
            DensityVolume columns = new DensityVolume(16, 1, 16, chunk.minBlockX(), 0, chunk.minBlockZ());
            try (ScopedDensityBuffer levels = this.noiseChunk.cachingSamplers().get(this.system.preliminarySurfaceFunction()).sampleVolume(columns)) {
                for (int i = 0; i < 256; i++) {
                    out.put(i, Mth.floor(levels.get(i)));
                }
            }
        }
    }

    /** MaterialSystem adds pillars and icebergs to these after or before the rules, so their chunks stay on the CPU. */
    private static final List<ResourceKey<Biome>> CPU_BIOMES = List.of(Biomes.ERODED_BADLANDS, Biomes.FROZEN_OCEAN, Biomes.DEEP_FROZEN_OCEAN);
    private static final int OTHER_BIOME = 255;

    private static final String LIBRARY = """
        ulong zoom_next(ulong r, long c) { return r * (r * 6364136223846793005ul + 1442695040888963407ul) + (ulong)c; }
        // BiomeManager.getBiome in units of 1/10240 block cells: a quarter is 2560 and one step of the fiddle, 0.9/1024, is 9
        int zoom_fiddle(ulong r) { return ((int)((r >> 24) & 1023ul) - 512) * 9; }
        int biome_at(global const uchar *biomes, int originX, int originZ, int x, int y, int z) {
            x -= 2; y -= 2; z -= 2;
            int px = x >> 2, py = y >> 2, pz = z >> 2;
            global const uchar *cell = biomes + ((py - BIOME_MIN_Y) * 6 + pz - (originZ >> 2) + 1) * 6 + px - (originX >> 2) + 1;
            int found[8];
            bool same = true;
            for (int i = 0; i < 8; i++) {
                found[i] = cell[((i >> 1 & 1) * 6 + (i & 1)) * 6 + (i >> 2)];
                same = same && found[i] == found[0];
            }
            if (same) return found[0];
            int best = 0, bestDistance = INT_MAX;
            for (int i = 0; i < 8; i++) {
                int ox = i >> 2, oy = i >> 1 & 1, oz = i & 1;
                long cx = px + ox, cy = py + oy, cz = pz + oz;
                ulong r = BIOME_SEED;
                r = zoom_next(r, cx); r = zoom_next(r, cy); r = zoom_next(r, cz);
                r = zoom_next(r, cx); r = zoom_next(r, cy); r = zoom_next(r, cz);
                int dx = ((x & 3) - ox * 4) * 2560 + zoom_fiddle(r);
                r = zoom_next(r, (long)BIOME_SEED);
                int dy = ((y & 3) - oy * 4) * 2560 + zoom_fiddle(r);
                r = zoom_next(r, (long)BIOME_SEED);
                int dz = ((z & 3) - oz * 4) * 2560 + zoom_fiddle(r);
                int distance = dx * dx + dy * dy + dz * dz;
                if (bestDistance > distance) {
                    bestDistance = distance;
                    best = i;
                }
            }
            return found[best];
        }
        bool fades_out(ulong lo, ulong hi, int x, int y, int z, int from, int to) {
            ulong2 random = random_at(lo, hi, x, y, z);
            // in whole numbers, as float is too coarse for the probability
            return (long)(next_float(&random) * 16777216.0f) * (to - from) < (long)(to - y) << 24;
        }
        bool is_stone(uchar code) { int c = code & ~UPDATE; return c != AIR && c != FLUID && c != LAVA; }
        int top_of(global const uchar *out, int x, int z) {
            int y = HEIGHT - 1;
            while (y >= 0 && (out[(y * 16 + z) * 16 + x] & ~UPDATE) == AIR) y--; // aquifers also mark air for an update
            return y;
        }
        bool is_steep(global const uchar *out, int x, int z) {
            return top_of(out, x, min(z + 1, 15)) >= top_of(out, x, max(z - 1, 0)) + 4
                || top_of(out, max(x - 1, 0), z) >= top_of(out, min(x + 1, 15), z) + 4;
        }
        """;

    private final RandomState state;
    private final WorldGenerationContext context;
    private final GpuDensity.Compiler compiler;
    private final List<BlockState> palette;
    private final List<HolderSet<Biome>> biomeSets = new ArrayList<>();
    private final Map<HolderSet<Biome>, Integer> biomeSetIndex = new HashMap<>();
    private final Map<Holder<Biome>, Integer> biomeIds = new IdentityHashMap<>();
    private final Map<Noise, String> noises2d = new IdentityHashMap<>();
    private final Map<Noise, String> noises3d = new IdentityHashMap<>();
    private final StringBuilder rules = new StringBuilder();
    private final StringBuilder columnVariables = new StringBuilder();
    private final StringBuilder blockVariables = new StringBuilder();
    /** The kernel, to be appended after the terrain kernels. */
    final String source;
    final int biomeMinY, biomeCells;

    /** palette: block states by code. States of the rules are appended. Throws UnsupportedOperationException for rules it does not know. */
    GpuSurface(
        final Input input, final RandomState state, final NoiseGeneratorSettings settings, final int minY, final int height,
        final GpuDensity.Compiler compiler, final List<BlockState> palette
    ) {
        this.state = state;
        this.context = input.context;
        this.compiler = compiler;
        this.palette = palette;
        this.biomeMinY = minY - 2 >> 2;
        this.biomeCells = 36 * ((minY + height - 3 >> 2) + 2 - this.biomeMinY);
        if (settings.defaultFluid().getFluidState().isEmpty() || settings.defaultBlock().isAir() || !settings.defaultBlock().getFluidState().isEmpty()) {
            throw new UnsupportedOperationException("surface of " + settings.defaultBlock() + " and " + settings.defaultFluid());
        }
        String depthRandom = this.seeds(state.random);
        String depthNoise = this.sample(state.getOrCreateNoise(Noises.SURFACE), false);
        this.rule(settings.materialRule().value(), false);

        StringBuilder bands = new StringBuilder();
        for (BlockState band : state.surfaceSystem().clayBands) {
            bands.append(this.code(band)).append(',');
        }
        String column = this.columnVariables + "ulong2 depthRandom = random_at(" + depthRandom + ", blockX, 0, blockZ);\n"
            + "int surfaceDepth = (int)(" + depthNoise + " * 2.75f + 3.0f + next_float(&depthRandom) * 0.25f);\n" + """
                int minSurface = levels[z * 16 + x] + surfaceDepth - 8;
            """;
        this.source = "#define BIOME_SEED 0x" + Long.toHexString(input.region.getBiomeManager().biomeZoomSeed) + "ul\n"
            + "#define BIOME_MIN_Y (" + this.biomeMinY + ")\n"
            + "constant uchar BANDS[" + state.surfaceSystem().clayBands.length + "] = {" + bands + "};\n"
            + LIBRARY + """
            kernel void surface(
                TABLES, global const uchar *biomes, global const int *levels, global const float *in, global uchar *out, ulong never, ulong always, int originX, int originZ
            ) {
                int x = get_global_id(0), z = get_global_id(1), blockX = originX + x, blockZ = originZ + z;
                int y = top_of(out, x, z);
                if (y < 0) return;
            """ + column + """
                int above = 0, water = INT_MIN, bottom = INT_MAX, steep = -1;
                for (; y >= 0; y--) {
                    int block = (y * 16 + z) * 16 + x, blockY = MIN_Y + y, old = out[block] & ~UPDATE;
                    if (old == AIR) {
                        above = 0;
                        water = INT_MIN;
                        continue;
                    }
                    if (old == FLUID || old == LAVA) {
                        if (water == INT_MIN) water = blockY + 1;
                        continue;
                    }
                    if (bottom >= blockY) {
                        int next = y - 1;
                        while (next >= 0 && is_stone(out[(next * 16 + z) * 16 + x])) next--;
                        bottom = MIN_Y + next + 1;
                    }
                    above++;
                    if (old != SOLID) continue;
                    int below = blockY - bottom + 1, biome = -1, code = SOLID;
                    CELL;
            """ + this.blockVariables + "do {\n" + this.rules + "} while (false);\nif (code != SOLID) out[block] = code;\n}\n}\n" + """
            // MaterialSystem.topMaterial, -1 when no rule applies
            int top_material(
                TABLES, global const uchar *biomes, global const int *levels, global const float *in, global uchar *out, ulong never, ulong always, int originX, int originZ,
                int x, int y, int z, int water
            ) {
                int blockX = originX + x, blockY = MIN_Y + y, blockZ = originZ + z, above = 1, below = 1, biome = -1, steep = -1, code = -1;
                CELL;
            """ + column + this.blockVariables + "do {\n" + this.rules + "} while (false);\nreturn code;\n}\n" + GpuCarvers.kernel(palette);
        if (palette.size() > GpuDensity.UPDATE) {
            throw new UnsupportedOperationException(palette.size() + " different blocks");
        }
    }

    /** Whether this chunk's surface can be built on the GPU. */
    static boolean covers(final Input input) {
        for (Holder<Biome> biome : input.possibleBiomes) {
            for (ResourceKey<Biome> cpu : CPU_BIOMES) {
                if (biome.is(cpu)) {
                    return false;
                }
            }
        }
        return true;
    }

    /** Bit n is set when no biome (all = false) or every biome (all = true) of the chunk is in the n-th set of the rules. */
    long matching(final Set<Holder<Biome>> possible, final boolean all) {
        long result = 0L;
        for (int i = 0; i < this.biomeSets.size(); i++) {
            HolderSet<Biome> set = this.biomeSets.get(i);
            boolean matches = true;
            for (Holder<Biome> biome : possible) {
                if (set.contains(biome) != all) {
                    matches = false;
                    break;
                }
            }
            result |= matches ? 1L << i : 0L;
        }
        return result;
    }

    boolean needsBiomes(final long never, final long always) {
        return Long.bitCount(never | always) != this.biomeSets.size();
    }

    /** Writes the ids of the biome cells that blocks of the chunk can be assigned to, x fastest, then z, then y. */
    void writeBiomes(final Input input, final ByteBuffer out) {
        int minX = (input.chunk.getPos().getMinBlockX() >> 2) - 1, minZ = (input.chunk.getPos().getMinBlockZ() >> 2) - 1;
        int layers = this.biomeCells / 36;
        for (int z = 0; z < 6; z++) {
            for (int x = 0; x < 6; x++) {
                ChunkAccess chunk = input.region.getChunk(minX + x >> 2, minZ + z >> 2);
                Holder<Biome> last = null;
                byte id = 0;
                for (int y = 0; y < layers; y++) {
                    Holder<Biome> biome = chunk.getNoiseBiome(minX + x, this.biomeMinY + y, minZ + z);
                    if (biome != last) {
                        last = biome;
                        id = this.biomeIds.getOrDefault(biome, OTHER_BIOME).byteValue();
                    }
                    out.put((y * 6 + z) * 6 + x, id);
                }
            }
        }
    }

    private int code(final BlockState state) {
        int code = this.palette.indexOf(state);
        if (code < 0) {
            code = this.palette.size();
            this.palette.add(state);
        }
        return state.getFluidState().isEmpty() ? code : code | GpuDensity.UPDATE;
    }

    private String seeds(final PositionalRandomFactory factory) {
        if (factory instanceof XoroshiroRandomSource.XoroshiroPositionalRandomFactory random) {
            return "0x" + Long.toHexString(random.seedLo) + "ul, 0x" + Long.toHexString(random.seedHi) + "ul";
        }
        throw new UnsupportedOperationException("surface with the legacy random source");
    }

    /** An expression that computes the noise the first time it is needed in a column, or for a block when is3d. */
    private String sample(final Noise noise, final boolean is3d) {
        return (is3d ? this.noises3d : this.noises2d).computeIfAbsent(noise, key -> {
            String name = (is3d ? "b" : "c") + (is3d ? this.noises3d : this.noises2d).size();
            (is3d ? this.blockVariables : this.columnVariables).append("float ").append(name).append(" = 0.0f;\nbool has_")
                .append(name).append(" = false;\n");
            // a flag instead of NAN: OpenCL compilers may assume that there are no NANs
            return "(has_" + name + " ? " + name + " : (has_" + name + " = true, " + name + " = " + this.compiler.noise(noise, 1.0, is3d ? 1.0 : 0.0) + "))";
        });
    }

    /** Appends statements that set code and break when the rule applies. cpuOnly: inside a biome that covers() rejects. */
    private void rule(MaterialRule source, final boolean cpuOnly) {
        while (source instanceof MaterialRule.HolderHolder(Holder<MaterialRule> holder)) {
            source = holder.value();
        }
        switch (source) {
            case SequenceRule sequence -> {
                for (MaterialRule rule : sequence.sequence()) {
                    this.rule(rule, cpuOnly);
                }
            }
            case ConditionRule test -> {
                boolean inCpuBiome = cpuOnly || direct(test.ifTrue()) instanceof BiomeCondition biome
                    && biome.biomes().stream().allMatch(holder -> CPU_BIOMES.stream().anyMatch(holder::is));
                this.rules.append("if (").append(this.condition(test.ifTrue(), inCpuBiome)).append(") {\n");
                this.rule(test.thenRun(), inCpuBiome);
                this.rules.append("}\n");
            }
            case BlockRule block -> this.rules.append("{ code = ").append(this.code(block.resultState())).append("; break; }\n");
            case BandlandsRule bands -> this.rules.append("{ code = BANDS[(blockY + (int)floor(")
                .append(this.sample(this.state.surfaceSystem().clayBandsOffsetNoise, false))
                .append(" * 4.0f + 0.5f) + ").append(this.state.surfaceSystem().clayBands.length).append(") % ")
                .append(this.state.surfaceSystem().clayBands.length).append("]; break; }\n");
            case OreVeinRule vein -> this.vein(vein);
            default -> throw new UnsupportedOperationException("surface rule " + source.getClass().getName());
        }
    }

    private static MaterialCondition direct(MaterialCondition condition) {
        while (condition instanceof MaterialCondition.HolderHolder(Holder<MaterialCondition> holder)) {
            condition = holder.value();
        }
        return condition;
    }

    private void vein(final OreVeinRule vein) {
        this.rules.append("{\nfloat density;\n").append(this.compiler.assign("density", vein.density())).append("if (density > 0.0f) {\nulong2 random = random_at(")
            .append(this.seeds(this.state.getOrCreateRandomFactory(Identifier.withDefaultNamespace("ore")))).append("""
                , blockX, blockY, blockZ);
                if (next_float(&random) <= density) {
                    float richness, gap = 0.0f;
                """).append(this.compiler.assign("richness", vein.richness())).append("bool rich = next_float(&random) < richness;\nif (rich) ")
            .append(this.compiler.assign("gap", vein.fillerGap())).append("code = rich && gap < 0.0f ? (next_float(&random) < ")
            .append(bound(vein.rawOreChance())).append(" ? ").append(this.code(vein.rawOreBlock())).append(" : ").append(this.code(vein.oreBlock()))
            .append(") : ").append(this.code(vein.fillerBlock())).append(";\nbreak;\n}\n}\n}\n");
    }

    private String condition(final MaterialCondition source, final boolean cpuOnly) {
        return switch (direct(source)) {
            case AbovePreliminarySurfaceCondition above -> "blockY >= minSurface";
            case HoleCondition hole -> "surfaceDepth <= 0";
            case SteepCondition steep -> "(steep < 0 ? (steep = is_steep(out, x, z)) : steep) != 0";
            case NotCondition not -> "!(" + this.condition(not.target(), cpuOnly) + ")";
            case TemperatureCondition temperature when cpuOnly -> "false";
            case BiomeCondition biome -> this.biome(biome.biomes());
            case NoiseThresholdCondition threshold -> {
                String value = this.sample(this.state.getOrCreateNoise(threshold.noise()), threshold.is3d());
                yield value + " >= " + bound(threshold.minThreshold()) + " && " + value + " <= " + bound(threshold.maxThreshold());
            }
            case StoneDepthCondition depth -> (depth.surfaceType() == CaveSurface.CEILING ? "below" : "above") + " <= " + (1 + depth.offset())
                + (depth.addSurfaceDepth() ? " + surfaceDepth" : "")
                + (depth.secondaryDepthRange() == 0 ? "" : " + (int)((" + this.sample(this.state.getOrCreateNoise(Noises.SURFACE_SECONDARY), false)
                    + " + 1.0f) * 0.5f * " + depth.secondaryDepthRange() + ")");
            case WaterCondition water -> "water == INT_MIN || blockY" + (water.addStoneDepth() ? " + above" : "")
                + " >= water + (" + water.offset() + ") + surfaceDepth * (" + water.surfaceDepthMultiplier() + ")";
            case YCondition y -> "blockY" + (y.addStoneDepth() ? " + above" : "")
                + " >= (" + y.anchor().resolveY(this.context) + ") + surfaceDepth * (" + y.surfaceDepthMultiplier() + ")";
            case VerticalGradientCondition gradient -> this.gradient(
                gradient.randomName(), gradient.trueAtAndBelow().resolveY(this.context), gradient.falseAtAndAbove().resolveY(this.context)
            );
            case OptionallyFlatBedrockCondition bedrock -> {
                int from = bedrock.trueAtAndBelow().resolveY(this.context), to = bedrock.falseAtAndAbove().resolveY(this.context);
                if (this.context.level().paperConfig().environment.generateFlatBedrock) { // same as in its apply()
                    from = to = bedrock.isRoof() ? Math.max(from, to) - 1 : Math.min(from, to);
                }
                yield this.gradient(bedrock.randomName(), from, to);
            }
            default -> throw new UnsupportedOperationException("surface condition " + source.getClass().getName());
        };
    }

    private String gradient(final Identifier name, final int from, final int to) {
        return "blockY <= " + from + " || (blockY < " + to + " && fades_out(" + this.seeds(this.state.getOrCreateRandomFactory(name))
            + ", blockX, blockY, blockZ, " + from + ", " + to + "))";
    }

    private String biome(final HolderSet<Biome> biomes) {
        Integer index = this.biomeSetIndex.get(biomes);
        if (index == null) {
            index = this.biomeSets.size();
            if (index == 64) {
                throw new UnsupportedOperationException("more than 64 different biome conditions");
            }
            this.biomeSetIndex.put(biomes, index);
            this.biomeSets.add(biomes);
        }
        StringBuilder any = new StringBuilder("false");
        for (Holder<Biome> biome : biomes) {
            int id = this.biomeIds.computeIfAbsent(biome, key -> this.biomeIds.size());
            if (id >= OTHER_BIOME) {
                throw new UnsupportedOperationException("too many biomes");
            }
            any.append(" || biome == ").append(id);
        }
        return "!(never >> " + index + " & 1ul) && ((always >> " + index
            + " & 1ul) || ((biome = biome < 0 ? biome_at(biomes, originX, originZ, blockX, blockY, blockZ) : biome), (" + any + ")))";
    }

    private static String bound(final double value) {
        return "(" + Float.toHexString((float)Math.clamp(value, -Float.MAX_VALUE, Float.MAX_VALUE)) + "f)";
    }
}
