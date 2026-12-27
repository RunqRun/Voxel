package net.minecraft.world.level.levelgen;

import ca.spottedleaf.moonrise.patches.collisions.CollisionUtil;
import com.google.common.collect.MapMaker;
import com.mojang.logging.LogUtils;
import fork.voxel.VoxelConfig;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.CarvingMask;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainer;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.levelgen.synth.BlendedNoise;
import net.minecraft.world.level.levelgen.synth.ImprovedNoise;
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import org.jspecify.annotations.Nullable;
import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.slf4j.Logger;

import static org.lwjgl.opencl.CL10.*;

/**
 * Compiles a world's density functions to OpenCL and evaluates a whole chunk per dispatch:
 * kernel "corners" fills every interpolator's cell corners, kernel "blocks" interpolates them and
 * decides each block: density, aquifers (same steps as NoiseBasedAquifer.computeSubstance) and ore
 * veins (OreVeinifier). Kernels "surface" and "carve" then apply the surface rules and dig caves and
 * canyons, see GpuSurface and GpuCarvers. The CPU only packs the result into the chunk. gpu.terrain in voxel.yml enables it at
 * startup, /voxel feature terrain on|off switches it while running.
 *
 * Coordinates are split into lattice cell + fraction on the CPU in double, so float on the GPU
 * stays accurate far from spawn. A GPU failure throws instead of silently switching to the CPU.
 */
public final class GpuDensity {
    private static volatile boolean enabled;
    /** Generate every chunk on the CPU too, keep that one and log how many blocks the GPU decided differently. */
    public static final boolean VERIFY = Boolean.getBoolean("voxel.gpu.verify");
    private static final Logger LOGGER = LogUtils.getLogger();
    // shortcut: programs of unloaded worlds are never released, matters only if worlds are created in a loop.
    private static final Map<RandomState, Optional<GpuDensity>> PROGRAMS = new MapMaker().weakKeys().makeMap();

    static {
        if (VoxelConfig.current().gpuTerrain()) {
            try {
                enable();
            } catch (IllegalStateException e) {
                LOGGER.error("[Voxel GPU] terrain is generated on the CPU, {}", e.getMessage());
            }
        }
    }

    private final int cellWidth, cellHeight, cornersXZ, cornersY, minY, lavaBelow;
    private final int points, blocks, interpolatorCount, flatCount, cornerOctaves, aquiferCells;
    private final Octave[] octaves;
    private final @Nullable GpuSurface surface;
    private final BlockState[] states;
    private final long program, perms, weights, yCells, yFracs, yFudged;
    private final ThreadLocal<Worker> workers = ThreadLocal.withInitial(Worker::new);

    public static boolean enabled() {
        return enabled;
    }

    /** Throws, and stays off, when there is no usable GPU. */
    public static void enable() {
        try {
            check(clReleaseCommandQueue(Device.queue()));
        } catch (Throwable e) { // no OpenCL driver surfaces as an Error
            Throwable cause = e;
            while (cause.getCause() != null) {
                cause = cause.getCause();
            }
            // only the text: log4j fails to print a stack trace that contains the class that could not be initialised
            throw new IllegalStateException("no usable GPU: " + cause);
        }
        enabled = true;
    }

    public static void disable() {
        enabled = false;
    }

    /** Null when the world uses density functions the compiler does not know; it then always uses the CPU. */
    static @Nullable GpuDensity get(
        final RandomState state, final NoiseGeneratorSettings settings, final NoiseRouter router, final List<? extends DensityFunction> interpolators,
        final int cellWidth, final int cellHeight, final int cellCountXZ, final int cellCountY, final int minY, final GpuSurface.@Nullable Input input
    ) {
        Optional<GpuDensity> program = PROGRAMS.get(state);
        if (program == null) {
            // Guava's weak map may run computeIfAbsent on several threads at once, so compile under a lock
            synchronized (PROGRAMS) {
                program = PROGRAMS.get(state);
                if (program == null) {
                    PROGRAMS.put(state, program = compile(state, settings, router, interpolators, cellWidth, cellHeight, cellCountXZ, cellCountY, minY, input));
                }
            }
        }
        return program.orElse(null);
    }

    private static Optional<GpuDensity> compile(
        final RandomState state, final NoiseGeneratorSettings settings, final NoiseRouter router, final List<? extends DensityFunction> interpolators,
        final int cellWidth, final int cellHeight, final int cellCountXZ, final int cellCountY, final int minY, final GpuSurface.@Nullable Input input
    ) {
        Compiler compiler = new Compiler(interpolators, cellWidth);
        String source;
        try {
            source = compiler.source(state, settings, router);
        } catch (UnsupportedOperationException e) {
            LOGGER.warn("[Voxel GPU] this world stays on the CPU, unsupported: {}", e.getMessage());
            return Optional.empty();
        }
        List<BlockState> palette = palette(settings);
        GpuSurface surface = null;
        if (input != null) {
            int octaves = compiler.octaves.size();
            try {
                surface = new GpuSurface(
                    input, state, settings, minY, cellCountY * cellHeight, (noise, is3d) -> compiler.noise(noise, 1.0, is3d ? 1.0 : 0.0), palette
                );
                source += surface.source;
            } catch (UnsupportedOperationException e) {
                LOGGER.info("[Voxel GPU] the surface of this world is built on the CPU, unsupported: {}", e.getMessage());
                compiler.octaves.subList(octaves, compiler.octaves.size()).clear();
                palette = palette(settings);
            }
        }
        GpuDensity result = new GpuDensity(compiler, source, surface, palette, settings, cellWidth, cellHeight, cellCountXZ + 1, cellCountY + 1, minY);
        LOGGER.info("[Voxel GPU] compiled {} interpolators, {} noise octaves, surface on the {}", result.interpolatorCount, result.octaves.length, surface == null ? "CPU" : "GPU");
        return Optional.of(result);
    }

    private GpuDensity(
        final Compiler compiler, final String source, final @Nullable GpuSurface surface, final List<BlockState> palette, final NoiseGeneratorSettings settings,
        final int cellWidth, final int cellHeight, final int cornersXZ, final int cornersY, final int minY
    ) {
        this.surface = surface;
        this.states = palette.toArray(new BlockState[UPDATE]);
        this.cellWidth = cellWidth;
        this.cellHeight = cellHeight;
        this.cornersXZ = cornersXZ;
        this.cornersY = cornersY;
        this.minY = minY;
        this.lavaBelow = lavaBelow(settings);
        this.points = cornersXZ * cornersY * cornersXZ;
        this.blocks = 256 * (cornersY - 1) * cellHeight;
        this.interpolatorCount = compiler.interpolators.size();
        this.flatCount = compiler.flats.size();
        this.octaves = compiler.octaves.toArray(Octave[]::new);
        this.cornerOctaves = compiler.cornerOctaves;
        int height = this.blocks / 256;
        int minAquiferRow = Math.floorDiv(minY + 1, 12) - 1;
        this.aquiferCells = settings.isAquifersEnabled() ? 9 * (Math.floorDiv(minY + height + 1, 12) + 2 - minAquiferRow) : 1;

        String options = String.format(
            "-DNXZ=%d -DNY=%d -DCW=%d -DCH=%d -DMIN_Y=%d -DPOINTS=%d -DHEIGHT=%d -DCORNER_OCTAVES=%d -DSEA_LEVEL=%d -DLAVA_BELOW=%d -DAQUIFERS=%d -DMIN_ROW=%d",
            cornersXZ, cornersY, cellWidth, cellHeight, minY, this.points, height, this.cornerOctaves,
            settings.seaLevel(), lavaBelow(settings), settings.isAquifersEnabled() ? 1 : 0, minAquiferRow
        );
        this.program = Device.build(source, options);

        // everything that does not depend on the chunk position is uploaded once
        int count = Math.max(1, this.octaves.length);
        ByteBuffer perm = MemoryUtil.memAlloc(count * 256);
        ByteBuffer weight = MemoryUtil.memAlloc(count * 4);
        int rows = Math.max(1, this.cornerOctaves * cornersY + (this.octaves.length - this.cornerOctaves) * height);
        ByteBuffer cells = MemoryUtil.memAlloc(rows * 4);
        ByteBuffer fracs = MemoryUtil.memAlloc(rows * 4);
        ByteBuffer fudged = MemoryUtil.memAlloc(rows * 4);
        int at = 0;
        for (int o = 0; o < this.octaves.length; o++) {
            Octave octave = this.octaves[o];
            perm.put(o * 256, octave.noise.p);
            weight.putFloat(o * 4, (float)octave.weight);
            boolean corner = o < this.cornerOctaves;
            for (int i = 0; i < (corner ? cornersY : height); i++, at += 4) {
                double limit = (minY + i * (corner ? cellHeight : 1)) * octave.yScale;
                double y = PerlinNoise.wrap(limit * octave.factor) + octave.noise.yo;
                int cell = Mth.floor(y);
                double yr = y - cell;
                double fudge = 0.0;
                if (octave.smear != 0.0) {
                    double yFudge = limit * octave.factor;
                    fudge = Mth.floor((yFudge >= 0.0 && yFudge < yr ? yFudge : yr) / octave.smear + 1.0E-7F) * octave.smear;
                }
                cells.putInt(at, cell);
                fracs.putFloat(at, (float)yr);
                fudged.putFloat(at, (float)(yr - fudge));
            }
        }
        this.perms = Device.constant(perm);
        this.weights = Device.constant(weight);
        this.yCells = Device.constant(cells);
        this.yFracs = Device.constant(fracs);
        this.yFudged = Device.constant(fudged);
    }

    /** One code per block, x fastest, then z, then y. The array is reused: valid until this thread's next call. */
    byte[] run(
        final List<? extends DensityFunction> interpolators, final Aquifer aquifer, final DensityFunctions.BeardifierOrMarker beardifier,
        final int blockX, final int blockZ, final GpuSurface.@Nullable Input input
    ) {
        if (interpolators.size() != this.interpolatorCount) {
            throw new IllegalStateException("[Voxel GPU] chunk has " + interpolators.size() + " interpolators, compiled " + this.interpolatorCount);
        }
        return this.workers.get().run(new Compiler(interpolators, this.cellWidth).collectFlats(), aquifer, beardifier, blockX, blockZ, input);
    }

    /** Whether run() also builds the surface of this chunk. */
    boolean buildsSurface(final GpuSurface.@Nullable Input input) {
        return this.surface != null && input != null && GpuSurface.covers(input);
    }

    /** Block codes, the same numbers as in the kernel. */
    private static final int AIR = 1, FLUID = 2, LAVA = 3;
    /** Added to the code of a fluid block that has to be ticked once the chunk is loaded. */
    static final int UPDATE = 64;
    /** Added to the code of a block that a cave or canyon has reached: its bit in the carving mask. */
    private static final int CARVED = 128;
    /** The part of a code that is the index of the block state. */
    private static final int CODE = 63;

    /** Block states by code. The surface rules append theirs. */
    private static List<BlockState> palette(final NoiseGeneratorSettings settings) {
        return new ArrayList<>(List.of(
            settings.defaultBlock(), Blocks.AIR.defaultBlockState(), settings.defaultFluid(), Blocks.LAVA.defaultBlockState(),
            Blocks.COPPER_ORE.defaultBlockState(), Blocks.RAW_COPPER_BLOCK.defaultBlockState(), Blocks.GRANITE.defaultBlockState(),
            Blocks.DEEPSLATE_IRON_ORE.defaultBlockState(), Blocks.RAW_IRON_BLOCK.defaultBlockState(), Blocks.TUFF.defaultBlockState()
        ));
    }

    /** NoiseBasedChunkGenerator.createFluidPicker: lava below this height, the default fluid up to sea level. */
    private static int lavaBelow(final NoiseGeneratorSettings settings) {
        return Math.min(-54, settings.seaLevel());
    }

    /** Writes the result of run() into the chunk: blocks, both worldgen heightmaps and the fluids to update. */
    void fill(final ChunkAccess chunk, final byte[] blocks) {
        BlockState[] states = this.states;
        int minY = this.minY, height = this.blocks / 256;
        int minX = chunk.getPos().getMinBlockX(), minZ = chunk.getPos().getMinBlockZ();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int top = 0; // blocks above are air
        for (int start = (height - 16) * 256; start >= 0; start -= 4096) {
            int[] codes = new int[256], counts = new int[CODE + 1];
            for (int i = start; i < start + 4096; i++) {
                codes[blocks[i] & 255]++;
            }
            int updates = 0, carved = 0;
            for (int code = 0; code < 256; code++) {
                counts[code & CODE] += codes[code];
                updates += (code & UPDATE) != 0 ? codes[code] : 0;
                carved += (code & CARVED) != 0 ? codes[code] : 0;
            }
            for (int i = start; carved != 0; i++) {
                if ((blocks[i] & CARVED) != 0) {
                    carved--;
                    ((ProtoChunk)chunk).getOrCreateCarvingMask().set(i & 15, minY + (i >> 8), i >> 4 & 15);
                }
            }
            if (counts[AIR] == 4096) {
                continue;
            }
            top = Math.max(top, start + 4096);
            int y = minY + start / 256;
            fill(chunk.getSection(chunk.getSectionIndex(y)), blocks, start, counts, states);
            for (int i = start + 4095; updates != 0 && i >= start; i--) {
                if ((blocks[i] & UPDATE) != 0) {
                    updates--;
                    chunk.markPosForPostProcessing(pos.set(minX + (i & 15), minY + (i >> 8), minZ + (i >> 4 & 15)));
                }
            }
        }

        Heightmap floor = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.OCEAN_FLOOR_WG);
        Heightmap surface = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.WORLD_SURFACE_WG);
        for (int column = 0; column < 256; column++) {
            boolean surfaceFound = false;
            for (int i = top - 256 + column; i >= 0; i -= 256) {
                BlockState state = states[blocks[i] & CODE];
                if (state.isAir()) {
                    continue;
                }
                if (!surfaceFound) {
                    surface.update(column & 15, minY + (i >> 8), column >> 4, state);
                    surfaceFound = true;
                }
                if (Heightmap.Types.OCEAN_FLOOR_WG.isOpaque().test(state)) {
                    floor.update(column & 15, minY + (i >> 8), column >> 4, state);
                    break;
                }
            }
        }
    }

    private static void fill(final LevelChunkSection section, final byte[] blocks, final int start, final int[] counts, final BlockState[] states) {
        PalettedContainer<BlockState> container = section.getStates();
        boolean empty = section.hasOnlyAir();
        long[] ids = new long[CODE + 1];
        // twice: adding a state can replace the palette and with it the earlier ids
        for (int pass = 0; empty && pass < 2; pass++) {
            for (int code = 0; code <= CODE; code++) {
                if (counts[code] != 0) {
                    ids[code] = container.data.palette().idFor(states[code], container);
                }
            }
        }
        if (!empty || container.data.storage().getBits() != 4) {
            for (int i = 0; i < 4096; i++) {
                BlockState state = states[blocks[start + i] & CODE];
                if (!state.isAir()) {
                    section.setBlockState(i & 15, i >> 8, i >> 4 & 15, state, false);
                }
            }
            return;
        }
        long[] raw = container.data.storage().getRaw();
        for (int word = 0, i = start; word < raw.length; word++) {
            long packed = 0L;
            for (int shift = 0; shift < 64; shift += 4) {
                packed |= ids[blocks[i++] & CODE] << shift;
            }
            raw[word] = packed;
        }
        int nonEmpty = 0, fluid = 0;
        for (int code = 0; code <= CODE; code++) {
            int count = counts[code];
            if (count == 0) {
                continue;
            }
            BlockState state = states[code];
            if (state.isRandomlyTicking() || state.getFluidState().isRandomlyTicking() || CollisionUtil.isSpecialCollidingBlock(state)) {
                section.recalcBlockCounts();
                return;
            }
            nonEmpty += state.isAir() ? 0 : count;
            fluid += state.getFluidState().isEmpty() ? 0 : count;
        }
        section.setPlainBlockCounts(nonEmpty, fluid);
    }

    private static long verified, wrongBlocks, wrongUpdates;

    void verify(final int code, final BlockState state, final boolean update) {
        synchronized (GpuDensity.class) {
            this.verifyLocked(code, state, update);
        }
    }

    private void verifyLocked(final int code, final BlockState state, final boolean update) {
        wrongBlocks += this.states[code & CODE] != state ? 1 : 0;
        wrongUpdates += !state.getFluidState().isEmpty() && update != ((code & UPDATE) != 0) ? 1 : 0;
        if (++verified % 10_000_000 == 0) {
            LOGGER.info("[Voxel GPU] verified {} blocks, {} wrong, {} wrong fluid updates", verified, wrongBlocks, wrongUpdates);
        }
    }

    private static long verifiedChunks, wrongChunkBlocks, wrongMasks, wrongFinalUpdates;
    private static final Map<String, Integer> WRONG = new java.util.TreeMap<>();

    /** Compares a chunk after the surface step, or the carver step if the GPU did that too, with what the GPU made of it. */
    void verifyChunk(final ProtoChunk chunk, final byte[] expected, final boolean carvers) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int minX = chunk.getPos().getMinBlockX(), minZ = chunk.getPos().getMinBlockZ();
        CarvingMask mask = chunk.getOrCreateCarvingMask();
        java.util.BitSet updates = new java.util.BitSet();
        for (int section = 0; section < chunk.getPostProcessing().length; section++) {
            if (chunk.getPostProcessing()[section] != null) {
                for (short packed : chunk.getPostProcessing()[section]) {
                    pos.set(ProtoChunk.unpackOffsetCoordinates(packed, chunk.getSectionYFromSectionIndex(section), chunk.getPos()));
                    updates.set((pos.getY() - this.minY) << 8 | (pos.getZ() & 15) << 4 | pos.getX() & 15);
                }
            }
        }
        synchronized (GpuDensity.class) {
            for (int i = 0; i < expected.length; i++) {
                wrongMasks += carvers && mask.get(i & 15, this.minY + (i >> 8), i >> 4 & 15) != ((expected[i] & CARVED) != 0) ? 1 : 0;
                // vanilla gives carved lava below lava_level the mark of whichever block it looked at before; there is no air for it to flow to
                boolean staleMark = (expected[i] & (CARVED | CODE)) == (CARVED | LAVA) && i >> 8 <= 10;
                wrongFinalUpdates += !staleMark && updates.get(i) != ((expected[i] & UPDATE) != 0) ? 1 : 0;
                BlockState cpu = chunk.getBlockState(pos.set(minX + (i & 15), this.minY + (i >> 8), minZ + (i >> 4 & 15)));
                BlockState gpu = this.states[expected[i] & CODE];
                if (cpu != gpu) {
                    wrongChunkBlocks++;
                    WRONG.merge(cpu.getBlock() + " -> " + gpu.getBlock(), 1, Integer::sum);
                }
            }
            if (++verifiedChunks % 500 == 0) {
                LOGGER.info("[Voxel GPU] verified {} finished chunks, {} wrong blocks {}, {} wrong in the carving mask, {} wrong updates",
                    verifiedChunks, wrongChunkBlocks, WRONG, wrongMasks, wrongFinalUpdates);
            }
        }
    }

    private static void check(final int code) {
        if (code != CL_SUCCESS) {
            throw new IllegalStateException("[Voxel GPU] OpenCL error " + code);
        }
    }

    /** One Perlin octave at a fixed frequency: weight * noise(wrap(block * scale * factor) + offset). */
    private record Octave(ImprovedNoise noise, double xzScale, double yScale, double factor, double smear, double weight) {
    }

    /** Queue, kernels and buffers of one chunk thread. Chunk threads live as long as the server. */
    private final class Worker {
        private final long queue = Device.queue();
        private final long cornerKernel = Device.kernel(GpuDensity.this.program, "corners");
        private final long blockKernel = Device.kernel(GpuDensity.this.program, "blocks");
        private final int entries = Math.max(
            1, GpuDensity.this.cornerOctaves * 2 * GpuDensity.this.cornersXZ + (GpuDensity.this.octaves.length - GpuDensity.this.cornerOctaves) * 2 * 16
        );
        private final IntBuffer cells = MemoryUtil.memAllocInt(this.entries);
        private final FloatBuffer fracs = MemoryUtil.memAllocFloat(this.entries);
        private final FloatBuffer flat = MemoryUtil.memAllocFloat(Math.max(1, GpuDensity.this.flatCount * GpuDensity.this.cornersXZ * GpuDensity.this.cornersXZ));
        private final IntBuffer aquifer = MemoryUtil.memAllocInt(GpuDensity.this.aquiferCells * 4);
        private final Upload beard = new Upload(1024);
        private final GpuCarvers carvers = new GpuCarvers(GpuDensity.this.states);
        private final Upload carverShapes = new Upload(16384);
        private final ByteBuffer result = MemoryUtil.memAlloc(GpuDensity.this.blocks);
        private final byte[] blocks = new byte[GpuDensity.this.blocks];
        private final long cellsBuffer = Device.buffer(this.cells.capacity());
        private final long fracsBuffer = Device.buffer(this.fracs.capacity());
        private final long flatBuffer = Device.buffer(this.flat.capacity());
        private final long cornersBuffer = Device.buffer(GpuDensity.this.interpolatorCount * GpuDensity.this.points);
        private final long aquiferBuffer = Device.buffer(this.aquifer.capacity());
        private final long resultBuffer = Device.buffer(GpuDensity.this.blocks / 4);

        private final long surfaceKernel, carveKernel;
        private final ByteBuffer biomes;
        private final long biomesBuffer;

        private Worker() {
            GpuDensity d = GpuDensity.this;
            int biomeCells = d.surface == null ? 4 : d.surface.biomeCells;
            this.biomes = MemoryUtil.memCalloc(biomeCells);
            this.biomesBuffer = Device.buffer((biomeCells + 3) / 4);
            this.surfaceKernel = d.surface == null ? 0L : Device.kernel(d.program, "surface");
            this.carveKernel = d.surface == null ? 0L : Device.kernel(d.program, "carve");
            if (d.surface != null) {
                args(
                    this.carveKernel, d.perms, d.weights, this.cellsBuffer, this.fracsBuffer, d.yCells, d.yFracs, d.yFudged, this.biomesBuffer, this.resultBuffer
                );
                check(clSetKernelArg1p(this.carveKernel, 14, this.cornersBuffer));
                check(clSetKernelArg1p(this.carveKernel, 15, this.aquiferBuffer));
                args(
                    this.surfaceKernel, d.perms, d.weights, this.cellsBuffer, this.fracsBuffer, d.yCells, d.yFracs, d.yFudged, this.biomesBuffer, this.resultBuffer
                );
            }
            args(this.cornerKernel, d.perms, d.weights, this.cellsBuffer, this.fracsBuffer, d.yCells, d.yFracs, d.yFudged, this.flatBuffer, this.cornersBuffer);
            args(
                this.blockKernel, d.perms, d.weights, this.cellsBuffer, this.fracsBuffer, d.yCells, d.yFracs, d.yFudged,
                this.cornersBuffer, this.aquiferBuffer, this.beard.buffer, this.resultBuffer
            );
        }

        private static void args(final long kernel, final long... buffers) {
            for (int i = 0; i < buffers.length; i++) {
                check(clSetKernelArg1p(kernel, i, buffers[i]));
            }
        }

        private byte[] run(
            final List<DensityFunction> flats, final Aquifer aquifer, final DensityFunctions.BeardifierOrMarker beardifier, final int blockX, final int blockZ,
            final GpuSurface.@Nullable Input input
        ) {
            GpuDensity d = GpuDensity.this;
            int n = d.cornersXZ;
            int at = 0;
            for (int o = 0; o < d.octaves.length; o++) {
                Octave octave = d.octaves[o];
                boolean corner = o < d.cornerOctaves;
                int count = corner ? n : 16, step = corner ? d.cellWidth : 1;
                for (int i = 0; i < count; i++) {
                    this.put(at + i, (blockX + i * step) * octave.xzScale * octave.factor, octave.noise.xo);
                    this.put(at + count + i, (blockZ + i * step) * octave.xzScale * octave.factor, octave.noise.zo);
                }
                at += count * 2;
            }
            for (int f = 0; f < flats.size(); f++) {
                for (int z = 0; z < n; z++) {
                    for (int x = 0; x < n; x++) {
                        DensityFunction.SinglePointContext point = new DensityFunction.SinglePointContext(blockX + x * d.cellWidth, 0, blockZ + z * d.cellWidth);
                        this.flat.put((f * n + z) * n + x, (float)flats.get(f).compute(point));
                    }
                }
            }
            check(clEnqueueWriteBuffer(this.queue, this.cellsBuffer, false, 0, this.cells, null, null));
            check(clEnqueueWriteBuffer(this.queue, this.fracsBuffer, false, 0, this.fracs, null, null));
            check(clEnqueueWriteBuffer(this.queue, this.flatBuffer, false, 0, this.flat, null, null));
            int skipAbove = 0;
            if (aquifer instanceof Aquifer.NoiseBasedAquifer noiseBased) {
                skipAbove = noiseBased.writeCells(this.aquifer, blockX, blockZ, Math.max(d.minY, d.lavaBelow), d.minY + d.blocks / 256 - 1);
                check(clEnqueueWriteBuffer(this.queue, this.aquiferBuffer, false, 0, this.aquifer, null, null));
            }
            int[] parts = beardifier instanceof Beardifier near ? near.gpuParts(blockX, blockZ) : new int[0];
            this.beard.start(parts.length).put(parts);
            check(clSetKernelArg1p(this.blockKernel, 9, this.beard.send(this.queue)));
            check(clSetKernelArg1i(this.blockKernel, 11, parts.length / 8));
            check(clSetKernelArg1i(this.blockKernel, 12, skipAbove));
            check(clSetKernelArg1i(this.blockKernel, 13, blockX));
            check(clSetKernelArg1i(this.blockKernel, 14, blockZ));
            try (MemoryStack stack = MemoryStack.stackPush()) {
                check(clEnqueueNDRangeKernel(this.queue, this.cornerKernel, 3, null, stack.pointers(n, d.cornersY, n), null, null, null));
                check(clEnqueueNDRangeKernel(this.queue, this.blockKernel, 3, null, stack.pointers(16, 16, d.blocks / 256), null, null, null));
            }
            if (input != null) {
                this.surface(input, blockX, blockZ);
                check(clFlush(this.queue)); // the GPU works on the terrain while the CPU looks for caves
                this.carve(input, skipAbove);
            }
            check(clEnqueueReadBuffer(this.queue, this.resultBuffer, true, 0, this.result, null, null));
            this.result.get(0, this.blocks);
            return this.blocks;
        }

        private void surface(final GpuSurface.Input input, final int blockX, final int blockZ) {
            GpuSurface surface = GpuDensity.this.surface;
            long never = surface.matching(input.possibleBiomes(), false), always = surface.matching(input.possibleBiomes(), true);
            if (surface.needsBiomes(never, always)) {
                surface.writeBiomes(input, this.biomes);
                check(clEnqueueWriteBuffer(this.queue, this.biomesBuffer, false, 0, this.biomes, null, null));
            }
            for (long kernel : new long[] {this.surfaceKernel, this.carveKernel}) {
                check(clSetKernelArg1l(kernel, 9, never));
                check(clSetKernelArg1l(kernel, 10, always));
                check(clSetKernelArg4i(
                    kernel, 11,
                    input.noiseChunk().preliminarySurfaceLevel(blockX, blockZ), input.noiseChunk().preliminarySurfaceLevel(blockX + 16, blockZ),
                    input.noiseChunk().preliminarySurfaceLevel(blockX, blockZ + 16), input.noiseChunk().preliminarySurfaceLevel(blockX + 16, blockZ + 16)
                ));
                check(clSetKernelArg1i(kernel, 12, blockX));
                check(clSetKernelArg1i(kernel, 13, blockZ));
            }
            try (MemoryStack stack = MemoryStack.stackPush()) {
                check(clEnqueueNDRangeKernel(this.queue, this.surfaceKernel, 2, null, stack.pointers(16, 16), null, null, null));
            }
        }

        /** Lets the vanilla code walk along the caves and canyons near the chunk, and digs what it found on the GPU. */
        private void carve(final GpuSurface.Input input, final int skipAbove) {
            this.carvers.reset();
            input.carvers().accept(this.carvers);
            input.noiseChunk().carversBuilt = this.carvers.supported();
            if (!this.carvers.supported() || this.carvers.count() == 0) {
                return;
            }
            this.carvers.write(this.carverShapes.start(this.carvers.size()));
            check(clSetKernelArg1p(this.carveKernel, 16, this.carverShapes.send(this.queue)));
            check(clSetKernelArg1i(this.carveKernel, 17, this.carvers.count()));
            check(clSetKernelArg1i(this.carveKernel, 18, skipAbove));
            try (MemoryStack stack = MemoryStack.stackPush()) {
                check(clEnqueueNDRangeKernel(this.queue, this.carveKernel, 2, null, stack.pointers(16, 16), null, null, null));
            }
        }

        private void put(final int at, final double scaled, final double offset) {
            double value = PerlinNoise.wrap(scaled) + offset;
            int cell = Mth.floor(value);
            this.cells.put(at, cell);
            this.fracs.put(at, (float)(value - cell));
        }
    }

    /** A buffer whose size depends on the chunk. */
    private static final class Upload {
        private IntBuffer data;
        private long buffer;

        private Upload(final int size) {
            this.data = MemoryUtil.memAllocInt(size);
            this.buffer = Device.buffer(size);
        }

        /** Where to put the next size ints. The GPU must have finished with the previous ones. */
        private IntBuffer start(final int size) {
            if (size > this.data.capacity()) {
                MemoryUtil.memFree(this.data);
                check(clReleaseMemObject(this.buffer));
                this.data = MemoryUtil.memAllocInt(size * 2);
                this.buffer = Device.buffer(size * 2);
            }
            return this.data.clear();
        }

        private long send(final long queue) {
            this.data.flip();
            if (this.data.hasRemaining()) {
                check(clEnqueueWriteBuffer(queue, this.buffer, false, 0, this.data, null, null));
            }
            return this.buffer;
        }
    }

    private static final class Device {
        private static final long ID;
        private static final long CONTEXT;

        static {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                IntBuffer count = stack.mallocInt(1);
                check(clGetPlatformIDs(null, count));
                PointerBuffer platforms = stack.mallocPointer(count.get(0));
                check(clGetPlatformIDs(platforms, (IntBuffer)null));
                int wanted = VoxelConfig.current().gpuDevice();
                int found = 0;
                long platform = 0L, id = 0L;
                for (int i = 0; i < platforms.capacity(); i++) {
                    int result = clGetDeviceIDs(platforms.get(i), CL_DEVICE_TYPE_GPU, null, count);
                    if (result == CL_DEVICE_NOT_FOUND) {
                        continue;
                    }
                    check(result);
                    PointerBuffer devices = stack.mallocPointer(count.get(0));
                    check(clGetDeviceIDs(platforms.get(i), CL_DEVICE_TYPE_GPU, devices, (IntBuffer)null));
                    for (int d = 0; d < devices.capacity(); d++, found++) {
                        if (found == wanted) {
                            platform = platforms.get(i);
                            id = devices.get(d);
                        }
                    }
                }
                if (id == 0L) {
                    throw new IllegalStateException("[Voxel GPU] gpu.device in voxel.yml is " + wanted + ", but this machine has " + found + " GPU(s)");
                }
                ID = id;
                CL.createPlatformCapabilities(platform);
                IntBuffer error = stack.mallocInt(1);
                CONTEXT = clCreateContext(stack.pointers(CL_CONTEXT_PLATFORM, platform, 0), ID, null, 0, error);
                check(error.get(0));
                PointerBuffer size = stack.mallocPointer(1);
                check(clGetDeviceInfo(ID, CL_DEVICE_NAME, (ByteBuffer)null, size));
                ByteBuffer name = stack.malloc((int)size.get(0));
                check(clGetDeviceInfo(ID, CL_DEVICE_NAME, name, null));
                LOGGER.info("[Voxel GPU] using GPU {} of {}: {}", wanted, found, MemoryUtil.memUTF8(name, name.capacity() - 1));
            }
        }

        private static long build(final String source, final String options) {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                IntBuffer error = stack.mallocInt(1);
                long program = clCreateProgramWithSource(CONTEXT, source, error);
                check(error.get(0));
                if (clBuildProgram(program, ID, options, null, 0) != CL_SUCCESS) {
                    PointerBuffer size = stack.mallocPointer(1);
                    check(clGetProgramBuildInfo(program, ID, CL_PROGRAM_BUILD_LOG, (ByteBuffer)null, size));
                    ByteBuffer log = MemoryUtil.memAlloc((int)size.get(0));
                    check(clGetProgramBuildInfo(program, ID, CL_PROGRAM_BUILD_LOG, log, null));
                    throw new IllegalStateException("[Voxel GPU] kernel build failed:\n" + MemoryUtil.memUTF8(log));
                }
                return program;
            }
        }

        private static long constant(final ByteBuffer data) {
            int[] error = new int[1];
            long buffer = clCreateBuffer(CONTEXT, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, data, error);
            check(error[0]);
            MemoryUtil.memFree(data);
            return buffer;
        }

        private static long buffer(final int count) {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                IntBuffer error = stack.mallocInt(1);
                long buffer = clCreateBuffer(CONTEXT, CL_MEM_READ_WRITE, count * 4L, error);
                check(error.get(0));
                return buffer;
            }
        }

        private static long queue() {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                IntBuffer error = stack.mallocInt(1);
                long queue = clCreateCommandQueue(CONTEXT, ID, 0, error);
                check(error.get(0));
                return queue;
            }
        }

        private static long kernel(final long program, final String name) {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                IntBuffer error = stack.mallocInt(1);
                long kernel = clCreateKernel(program, name, error);
                check(error.get(0));
                return kernel;
            }
        }
    }

    /** Turns the density function tree into OpenCL. Every node becomes one float variable; branches stay lazy. */
    private static final class Compiler {
        private static final String LIBRARY = """
            #define P(i) ((int)p[(i) & 255])
            constant char GRAD[64] = {
                1,1,0,0, -1,1,0,0, 1,-1,0,0, -1,-1,0,0, 1,0,1,0, -1,0,1,0, 1,0,-1,0, -1,0,-1,0,
                0,1,1,0, 0,-1,1,0, 0,1,-1,0, 0,-1,-1,0, 1,1,0,0, 0,-1,1,0, -1,1,0,0, 0,-1,-1,0
            };
            float grad(int h, float x, float y, float z) {
                int g = (h & 15) * 4;
                return GRAD[g] * x + GRAD[g + 1] * y + GRAD[g + 2] * z;
            }
            float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
            float lerp(float a, float u, float v) { return u + a * (v - u); }
            float perlin(global const uchar *p, int X, int Y, int Z, float x, float y, float z, float yOriginal) {
                int x0 = P(X), x1 = P(X + 1);
                int a = P(x0 + Y) + Z, b = P(x0 + Y + 1) + Z, c = P(x1 + Y) + Z, d = P(x1 + Y + 1) + Z;
                float u = fade(x), v = fade(yOriginal), w = fade(z);
                return lerp(w,
                    lerp(v, lerp(u, grad(P(a), x, y, z), grad(P(c), x - 1, y, z)),
                            lerp(u, grad(P(b), x, y - 1, z), grad(P(d), x - 1, y - 1, z))),
                    lerp(v, lerp(u, grad(P(a + 1), x, y, z - 1), grad(P(c + 1), x - 1, y, z - 1)),
                            lerp(u, grad(P(b + 1), x, y - 1, z - 1), grad(P(d + 1), x - 1, y - 1, z - 1))));
            }
            float gradient(int y, float from, float to, float a, float b) {
                return lerp(clamp((y - from) / (to - from), 0.0f, 1.0f), a, b);
            }
            float squeeze(float v) { float c = clamp(v, -1.0f, 1.0f); return c / 2.0f - c * c * c / 24.0f; }
            #define TABLES global const uchar *perms, global const float *weights, global const int *cells, global const float *fracs, \\
                global const int *yCells, global const float *yFracs, global const float *yFudged
            #define TABLE_ARGS perms, weights, cells, fracs, yCells, yFracs, yFudged
            #define OCTAVES(from, to) octaves(from, to, ix, iy, iz, perms, weights, cells, fracs, yCells, yFracs, yFudged)
            #define BLOCK_OCTAVES(from, to) block_octaves(from, to, x, y, z, perms, weights, cells, fracs, yCells, yFracs, yFudged)
            float octaves(int from, int to, int ix, int iy, int iz, TABLES) {
                float sum = 0.0f;
                for (int o = from; o < to; o++) {
                    int x = o * 2 * NXZ + ix, y = o * NY + iy, z = (o * 2 + 1) * NXZ + iz;
                    sum += weights[o] * perlin(perms + o * 256, cells[x], yCells[y], cells[z], fracs[x], yFudged[y], fracs[z], yFracs[y]);
                }
                return sum;
            }
            // octaves used per block: their tables follow the corner ones and have an entry for every block
            float block_octaves(int from, int to, int bx, int by, int bz, TABLES) {
                float sum = 0.0f;
                for (int o = from; o < to; o++) {
                    int x = CORNER_OCTAVES * 2 * NXZ + (o - CORNER_OCTAVES) * 32 + bx, z = x - bx + 16 + bz;
                    int y = CORNER_OCTAVES * NY + (o - CORNER_OCTAVES) * HEIGHT + by;
                    sum += weights[o] * perlin(perms + o * 256, cells[x], yCells[y], cells[z], fracs[x], yFudged[y], fracs[z], yFracs[y]);
                }
                return sum;
            }

            #define SOLID 0
            #define AIR 1
            #define FLUID 2
            #define LAVA 3
            #define UPDATE 64
            #define CARVED 128
            #define CODE 63
            int global_fluid(int y) { return y < LAVA_BELOW ? LAVA : y < SEA_LEVEL ? FLUID : AIR; }
            // status = fluid level * 2 + (lava ? 1 : 0)
            int fluid_at(int status, int y) { return y < (status >> 1) ? ((status & 1) ? LAVA : FLUID) : AIR; }
            // the part of calculatePressure without the noise
            float pressure_gradient(int status1, int status2, int y) {
                float level1 = status1 >> 1, level2 = status2 >> 1;
                float above = y + 0.5f - 0.5f * (level1 + level2);
                float inside = fabs(level1 - level2) / 2.0f - fabs(above);
                if (above > 0.0f) {
                    return inside > 0.0f ? inside / 1.5f : inside / 2.5f;
                }
                inside += 3.0f;
                return inside > 0.0f ? inside / 3.0f : inside / 10.0f;
            }
            float bury(float x, float y, float z) { return 1.0f - clamp(sqrt(x * x + y * y + z * z) / 6.0f, 0.0f, 1.0f); }
            // one term of Beardifier.compute, b is an entry of Beardifier.gpuParts. No part reaches further than 12 blocks.
            float beard_part(int8 b, int x, int y, int z) {
                enum { BURY = 1, BEARD_THIN, BEARD_BOX, ENCAPSULATE, JUNCTION };
                int kind = b.s7, ground = y - b.s3, dx = x - b.s0, dy = ground, dz = z - b.s2;
                if (kind != JUNCTION) {
                    dx = max(0, max(-dx, x - b.s4));
                    dz = max(0, max(-dz, z - b.s6));
                    if (kind == BEARD_BOX) dy = max(0, max(-ground, y - b.s5));
                    if (kind == ENCAPSULATE) dy = max(0, max(b.s1 - y, y - b.s5));
                }
                if (kind == 0 || abs(dx) > 12 || abs(dy) > 12 || abs(dz) > 12) return 0.0f;
                if (kind == BURY) return bury(dx, dy / 2.0f, dz);
                if (kind == ENCAPSULATE) return bury(dx / 2.0f, dy / 2.0f, dz / 2.0f) * 0.8f;
                if (dx == 12 || dy == 12 || dz == 12) return 0.0f;
                // Mth.fastInvSqrt is off by up to 0.2 %, which decides blocks: the same steps in float
                float offset = ground + 0.5f, square = (dx * dx + dz * dz + ground * (ground + 1)) + 0.25f;
                float inverse = as_float(0x5f375a86 - (as_int(square / 2.0f) >> 1));
                inverse *= 1.5f - square / 4.0f * inverse * inverse;
                float fade = exp(-((dx * dx + dz * dz + dy * (dy + 1)) + 0.25f) / 16.0f);
                return -offset * inverse / 2.0f * fade * (kind == JUNCTION ? 0.4f : 0.8f);
            }
            ulong2 random_at(ulong lo, ulong hi, int x, int y, int z) {
                ulong seed = (ulong)(long)(int)((uint)x * 3129871u) ^ (ulong)(long)z * 116129781ul ^ (ulong)(long)y;
                seed = seed * seed * 42317861ul + seed * 11ul;
                return (ulong2)((ulong)((long)seed >> 16) ^ lo, hi);
            }
            float next_float(ulong2 *s) {
                ulong a = s->x, b = s->y;
                ulong result = rotate(a + b, (ulong)17) + a;
                b ^= a;
                s->x = rotate(a, (ulong)49) ^ b ^ (b << 21);
                s->y = rotate(b, (ulong)28);
                return (float)(int)(result >> 40) * 5.9604645E-8f;
            }
            """;

        private final List<? extends DensityFunction> interpolators;
        private final int cellWidth;
        private final Map<DensityFunction, Integer> interpolatorIndex = new IdentityHashMap<>();
        private final Map<DensityFunction, Integer> flatIndex = new IdentityHashMap<>();
        private final List<DensityFunction> flats = new ArrayList<>();
        private final List<Octave> octaves = new ArrayList<>();
        private final StringBuilder code = new StringBuilder();
        private boolean perBlock;
        private int cornerOctaves;
        private int variables;

        private Compiler(final List<? extends DensityFunction> interpolators, final int cellWidth) {
            this.interpolators = interpolators;
            this.cellWidth = cellWidth;
            for (int i = 0; i < interpolators.size(); i++) {
                this.interpolatorIndex.put(interpolators.get(i), i);
            }
        }

        private String source(final RandomState state, final NoiseGeneratorSettings settings, final NoiseRouter router) {
            if (16 % this.cellWidth != 0) {
                throw new UnsupportedOperationException("cell width " + this.cellWidth);
            }
            boolean aquifers = settings.isAquifersEnabled(), veins = settings.oreVeinsEnabled();
            if (aquifers && !settings.defaultFluid().is(Blocks.WATER)) {
                throw new UnsupportedOperationException("aquifers with " + settings.defaultFluid());
            }
            if (SharedConstants.DEBUG_AQUIFERS || SharedConstants.DEBUG_ORE_VEINS || SharedConstants.DEBUG_DISABLE_FLUID_GENERATION
                || SharedConstants.DEBUG_ONLY_GENERATE_HALF_THE_WORLD || SharedConstants.debugGenerateSquareTerrainWithoutNoise) {
                throw new UnsupportedOperationException("worldgen debug flags");
            }
            long seedLo = 0L, seedHi = 0L;
            if (veins) {
                if (!(state.oreRandom() instanceof XoroshiroRandomSource.XoroshiroPositionalRandomFactory random)) {
                    throw new UnsupportedOperationException("ore veins with the legacy random source");
                }
                seedLo = random.seedLo;
                seedHi = random.seedHi;
            }
            this.code.append(String.format("#define ORE_SEED_LO 0x%xul\n#define ORE_SEED_HI 0x%xul\n", seedLo, seedHi)).append(LIBRARY).append("""
                kernel void corners(TABLES, global const float *flat, global float *out) {
                int ix = get_global_id(0), iy = get_global_id(1), iz = get_global_id(2);
                int blockY = MIN_Y + iy * CH, point = (iz * NY + iy) * NXZ + ix;
                """);
            Map<DensityFunction, String> memo = new IdentityHashMap<>();
            for (int i = 0; i < this.interpolators.size(); i++) {
                String value = this.emit(((DensityFunctions.MarkerOrMarked)this.interpolators.get(i)).wrapped(), memo);
                this.code.append("out[").append(i).append(" * POINTS + point] = ").append(value).append(";\n");
            }
            this.cornerOctaves = this.octaves.size();
            this.perBlock = true;
            this.code.append("""
                }
                float corner(global const float *c, int i, int at, float fx, float fy, float fz) {
                    c += i * POINTS + at;
                    global const float *d = c + NXZ * NY;
                    return lerp(fz, lerp(fy, lerp(fx, c[0], c[1]), lerp(fx, c[NXZ], c[NXZ + 1])),
                                    lerp(fy, lerp(fx, d[0], d[1]), lerp(fx, d[NXZ], d[NXZ + 1])));
                }
                // NoiseBasedAquifer.computeSubstance: SOLID where the terrain stays
                int substance(
                    TABLES, global const float *in, global const int4 *aquifer, int skipAbove, float density, int x, int y, int z, int blockY
                ) {
                int at = (z / CW * NY + y / CH) * NXZ + x / CW;
                float fx = (float)(x % CW) / CW, fy = (float)(y % CH) / CH, fz = (float)(z % CW) / CW;
                int code = density > 0.0f ? SOLID : global_fluid(blockY);
                #if AQUIFERS
                if (code != SOLID && code != LAVA && blockY <= skipAbove) {
                    int d1 = INT_MAX, d2 = INT_MAX, d3 = INT_MAX, d4 = INT_MAX, i1 = 0, i2 = 0, i3 = 0, i4 = 0;
                    int column = x >= 5, line = z >= 5, row = (blockY + 1 + 12000) / 12 - 1000 - MIN_ROW;
                    for (int gx = column; gx <= column + 1; gx++) for (int gy = row - 1; gy <= row + 1; gy++) for (int gz = line; gz <= line + 1; gz++) {
                        int index = (gy * 3 + gz) * 3 + gx;
                        int3 d = aquifer[index].xyz - (int3)(x, blockY, z);
                        int distance = d.x * d.x + d.y * d.y + d.z * d.z;
                        if (d1 >= distance) {
                            i4 = i3; i3 = i2; i2 = i1; i1 = index;
                            d4 = d3; d3 = d2; d2 = d1; d1 = distance;
                        } else if (d2 >= distance) {
                            i4 = i3; i3 = i2; i2 = index;
                            d4 = d3; d3 = d2; d2 = distance;
                        } else if (d3 >= distance) {
                            i4 = i3; i3 = index;
                            d4 = d3; d3 = distance;
                        } else if (d4 >= distance) {
                            i4 = index;
                            d4 = distance;
                        }
                    }
                    int s1 = aquifer[i1].w, s2 = aquifer[i2].w, s3 = aquifer[i3].w, s4 = aquifer[i4].w;
                    code = fluid_at(s1, blockY);
                    // similarity(a, b) = 1 - (b - a) / 25, fluids may flow while it is at least similarity(100, 144)
                    if (d2 - d1 >= 25) {
                        if (d2 - d1 <= 44 && s1 != s2) code |= UPDATE;
                    } else if (code == FLUID && global_fluid(blockY - 1) == LAVA) {
                        code |= UPDATE;
                    } else {
                        float similar12 = 1.0f - (d2 - d1) / 25.0f, similar13 = 1.0f - (d3 - d1) / 25.0f, similar23 = 1.0f - (d3 - d2) / 25.0f;
                        float barrier = 0.0f;
                        bool sampled = false;
                        for (int pair = 0; pair < 3 && code != SOLID; pair++) {
                            float similar = pair == 0 ? 1.0f : pair == 1 ? similar13 : similar23;
                            if (similar <= 0.0f) continue;
                            int a = pair == 2 ? s2 : s1, b = pair == 0 ? s2 : s3;
                            int fluidA = fluid_at(a, blockY), fluidB = fluid_at(b, blockY);
                            float pressure = 0.0f;
                            if ((fluidA == LAVA && fluidB == FLUID) || (fluidA == FLUID && fluidB == LAVA)) {
                                pressure = 2.0f;
                            } else if ((a >> 1) != (b >> 1)) {
                                float gradient = pressure_gradient(a, b, blockY);
                                float noise = 0.0f;
                                if (gradient >= -2.0f && gradient <= 2.0f) {
                                    if (!sampled) {
                                        sampled = true;
                """);
            if (aquifers) {
                this.assign("barrier", router.barrierNoise(), new IdentityHashMap<>(), "%s");
            }
            this.code.append("""
                                    }
                                    noise = barrier;
                                }
                                pressure = 2.0f * (noise + gradient);
                            }
                            if (density + similar12 * similar * pressure > 0.0f) code = SOLID;
                        }
                        if (code != SOLID && (s1 != s2 || (d3 - d2 <= 44 && s2 != s3) || (d3 - d1 <= 44 && (s1 != s3 || (d4 - d1 <= 44 && s1 != s4))))) {
                            code |= UPDATE;
                        }
                    }
                }
                #endif
                    return code == (AIR | UPDATE) ? AIR : code;
                }
                kernel void blocks(
                    TABLES, global const float *in, global const int4 *aquifer, global const int8 *beard, global uchar *out,
                    int beardParts, int skipAbove, int originX, int originZ
                ) {
                int x = get_global_id(0), z = get_global_id(1), y = get_global_id(2), blockY = MIN_Y + y;
                int at = (z / CW * NY + y / CH) * NXZ + x / CW, block = (y * 16 + z) * 16 + x;
                float fx = (float)(x % CW) / CW, fy = (float)(y % CH) / CH, fz = (float)(z % CW) / CW;
                float density = 0.0f;
                """);
            this.assign("density", router.finalDensity(), new IdentityHashMap<>(), "%s");
            this.code.append("""
                for (int i = 0; i < beardParts; i++) density += beard_part(beard[i], x, blockY, z);
                int code = substance(TABLE_ARGS, in, aquifer, skipAbove, density, x, y, z, blockY);
                """);
            if (veins) {
                // copper 0..50, iron -60..-8
                this.code.append("if (code == SOLID && blockY >= -60 && blockY <= 50) {\nfloat toggle = 0.0f;\n");
                this.assign("toggle", router.veinToggle(), new IdentityHashMap<>(), "%s");
                this.code.append("""
                    bool copper = toggle > 0.0f;
                    float veininess = fabs(toggle);
                    int edge = copper ? min(50 - blockY, blockY) : min(-8 - blockY, blockY + 60);
                    if (edge >= 0 && veininess + gradient(edge, 0.0f, 20.0f, -0.2f, 0.0f) >= 0.4f) {
                        ulong2 random = random_at(ORE_SEED_LO, ORE_SEED_HI, originX + x, blockY, originZ + z);
                        if (next_float(&random) <= 0.7f) {
                            float ridged = 0.0f;
                    """);
                this.assign("ridged", router.veinRidged(), new IdentityHashMap<>(), "%s");
                this.code.append("""
                            if (ridged < 0.0f) {
                                float gap = -1.0f;
                                if (next_float(&random) < lerp(clamp((veininess - 0.4f) / (0.6f - 0.4f), 0.0f, 1.0f), 0.1f, 0.3f))
                    """);
                this.assign("gap", router.veinGap(), new IdentityHashMap<>(), "%s");
                this.code.append("""
                                code = (gap > -0.3f ? (next_float(&random) < 0.02f ? 5 : 4) : 6) + (copper ? 0 : 3);
                            }
                        }
                    }
                    }
                    """);
            }
            this.code.append("out[block] = code;\n}\n");
            return this.code.toString();
        }

        /** Same walk as source(), only to find this chunk's instances of the 2D inputs in the same order. */
        private List<DensityFunction> collectFlats() {
            Map<DensityFunction, Boolean> seen = new IdentityHashMap<>();
            for (DensityFunction interpolator : this.interpolators) {
                this.collectFlats(((DensityFunctions.MarkerOrMarked)interpolator).wrapped(), seen);
            }
            return this.flats;
        }

        private void collectFlats(final DensityFunction f, final Map<DensityFunction, Boolean> seen) {
            if (seen.put(f, true) != null) {
                return;
            }
            if (isFlat(f)) {
                this.flat(f);
                return;
            }
            for (DensityFunction child : children(f)) {
                this.collectFlats(child, seen);
            }
        }

        private int flat(final DensityFunction f) {
            Integer index = this.flatIndex.get(f);
            if (index == null) {
                this.flatIndex.put(f, index = this.flats.size());
                this.flats.add(f);
            }
            return index;
        }

        /** Functions of x and z only: the CPU already caches them for the biomes, so they are inputs. */
        private static boolean isFlat(final DensityFunction f) {
            return f instanceof DensityFunctions.EndIslandDensityFunction
                || f instanceof DensityFunctions.MarkerOrMarked marker
                    && (marker.type() == DensityFunctions.Marker.Type.FlatCache || marker.type() == DensityFunctions.Marker.Type.Cache2D);
        }

        /** Children in the order emit() visits them. */
        private static List<DensityFunction> children(final DensityFunction f) {
            return switch (f) {
                case DensityFunctions.MarkerOrMarked marker -> List.of(marker.wrapped());
                case DensityFunctions.HolderHolder holder -> List.of(holder.function().value());
                case DensityFunctions.MulOrAdd op -> List.of(op.input());
                case DensityFunctions.Ap2 op -> List.of(op.argument1(), op.argument2());
                case DensityFunctions.Mapped op -> List.of(op.input());
                case DensityFunctions.Clamp op -> List.of(op.input());
                case DensityFunctions.RangeChoice op -> List.of(op.input(), op.whenInRange(), op.whenOutOfRange());
                case DensityFunctions.IntervalSelect op -> {
                    List<DensityFunction> all = new ArrayList<>();
                    all.add(op.input());
                    all.addAll(op.functions());
                    yield all;
                }
                default -> List.of();
            };
        }

        private static String literal(final double value) {
            return "(" + Float.toHexString((float)value) + "f)";
        }

        private String variable(final String value) {
            String name = "v" + this.variables++;
            this.code.append("float ").append(name).append(" = ").append(value).append(";\n");
            return name;
        }

        /** Appends "target = f;" in its own scope: values computed inside are not visible outside. */
        private void assign(final String target, final DensityFunction f, final Map<DensityFunction, String> memo, final String format) {
            this.code.append("{\n");
            String value = this.emit(f, new IdentityHashMap<>(memo));
            this.code.append(target).append(" = ").append(String.format(format, value)).append(";\n}\n");
        }

        private String emit(final DensityFunction f, final Map<DensityFunction, String> memo) {
            String known = memo.get(f);
            if (known == null) {
                memo.put(f, known = this.emitNew(f, memo));
            }
            return known;
        }

        private String emitNew(final DensityFunction f, final Map<DensityFunction, String> memo) {
            if (this.perBlock) {
                Integer interpolator = this.interpolatorIndex.get(f);
                if (interpolator != null) {
                    return this.variable("corner(in, " + interpolator + ", at, fx, fy, fz)");
                }
            } else if (isFlat(f)) {
                return this.variable("flat[(" + this.flat(f) + " * NXZ + iz) * NXZ + ix]");
            }
            return switch (f) {
                case DensityFunctions.MarkerOrMarked marker when !isFlat(f) -> this.emit(marker.wrapped(), memo);
                case DensityFunctions.HolderHolder holder -> this.emit(holder.function().value(), memo);
                case DensityFunctions.Constant constant -> literal(constant.value());
                case DensityFunctions.BlendAlpha alpha -> literal(1.0);
                case DensityFunctions.BlendOffset offset -> literal(0.0);
                case DensityFunctions.YClampedGradient g -> this.variable(
                    "gradient(blockY, " + literal(g.fromY()) + ", " + literal(g.toY()) + ", " + literal(g.fromValue()) + ", " + literal(g.toValue()) + ")"
                );
                case DensityFunctions.MulOrAdd op -> this.variable(
                    this.emit(op.input(), memo) + (op.specificType() == DensityFunctions.MulOrAdd.Type.MUL ? " * " : " + ") + literal(op.argument())
                );
                case DensityFunctions.Clamp op -> this.variable(
                    "clamp(" + this.emit(op.input(), memo) + ", " + literal(op.minValue()) + ", " + literal(op.maxValue()) + ")"
                );
                case DensityFunctions.Mapped op -> {
                    String v = this.emit(op.input(), memo);
                    yield this.variable(switch (op.type()) {
                        case ABS -> "fabs(" + v + ")";
                        case SQUARE -> v + " * " + v;
                        case CUBE -> v + " * " + v + " * " + v;
                        case HALF_NEGATIVE -> v + " > 0.0f ? " + v + " : " + v + " * 0.5f";
                        case QUARTER_NEGATIVE -> v + " > 0.0f ? " + v + " : " + v + " * 0.25f";
                        case INVERT -> "1.0f / " + v;
                        case SQUEEZE -> "squeeze(" + v + ")";
                    });
                }
                case DensityFunctions.Ap2 op -> {
                    String first = this.emit(op.argument1(), memo);
                    if (op.type() == DensityFunctions.TwoArgumentSimpleFunction.Type.ADD) {
                        yield this.variable(first + " + " + this.emit(op.argument2(), memo));
                    }
                    String result = this.variable(first);
                    String[] lazy = switch (op.type()) {
                        case MUL -> new String[] {" != 0.0f", first + " * %s"};
                        case MIN -> new String[] {" >= " + literal(op.argument2().minValue()), "fmin(" + first + ", %s)"};
                        case MAX -> new String[] {" <= " + literal(op.argument2().maxValue()), "fmax(" + first + ", %s)"};
                        case ADD -> throw new AssertionError();
                    };
                    this.code.append("if (").append(first).append(lazy[0]).append(") ");
                    this.assign(result, op.argument2(), memo, lazy[1]);
                    yield result;
                }
                case DensityFunctions.RangeChoice op -> {
                    String input = this.emit(op.input(), memo);
                    String result = this.variable("0.0f");
                    this.code.append("if (").append(input).append(" >= ").append(literal(op.minInclusive())).append(" && ")
                        .append(input).append(" < ").append(literal(op.maxExclusive())).append(") ");
                    this.assign(result, op.whenInRange(), memo, "%s");
                    this.code.append("else ");
                    this.assign(result, op.whenOutOfRange(), memo, "%s");
                    yield result;
                }
                case DensityFunctions.IntervalSelect op -> {
                    String input = this.emit(op.input(), memo);
                    String result = this.variable("0.0f");
                    for (int i = 0; i < op.functions().size(); i++) {
                        if (i < op.thresholds().size()) {
                            this.code.append("if (").append(input).append(" < ").append(literal(op.thresholds().getDouble(i))).append(") ");
                        }
                        this.assign(result, op.functions().get(i), memo, "%s");
                        if (i < op.thresholds().size()) {
                            this.code.append("else ");
                        }
                    }
                    yield result;
                }
                case DensityFunctions.Noise op -> op.noise().noise() == null
                    ? literal(0.0)
                    : this.variable(this.noise(op.noise().noise(), op.xzScale(), op.yScale()));
                case BlendedNoise noise when !this.perBlock -> this.blended(noise);
                default -> throw new UnsupportedOperationException(f.getClass().getSimpleName() + (this.perBlock ? " per block" : ""));
            };
        }

        private String noise(final NormalNoise noise, final double xzScale, final double yScale) {
            int from = this.octaves.size();
            this.perlin(noise.first, xzScale, yScale, noise.valueFactor);
            this.perlin(noise.second, xzScale * 1.0181268882175227, yScale * 1.0181268882175227, noise.valueFactor);
            return (this.perBlock ? "BLOCK_OCTAVES(" : "OCTAVES(") + from + ", " + this.octaves.size() + ")";
        }

        private void perlin(final PerlinNoise noise, final double xzScale, final double yScale, final double scale) {
            double factor = noise.lowestFreqInputFactor;
            double valueFactor = noise.lowestFreqValueFactor;
            for (int i = 0; i < noise.noiseLevels.length; i++) {
                if (noise.noiseLevels[i] != null) {
                    this.octaves.add(new Octave(noise.noiseLevels[i], xzScale, yScale, factor, 0.0, noise.amplitudes.getDouble(i) * valueFactor * scale));
                }
                factor *= 2.0;
                valueFactor /= 2.0;
            }
        }

        private String blended(final BlendedNoise noise) {
            double smear = noise.yMultiplier * noise.smearScaleMultiplier;
            String main = this.variable(
                "(" + this.legacy(noise.mainNoise, 8, noise.xzMultiplier / noise.xzFactor, noise.yMultiplier / noise.yFactor, smear / noise.yFactor)
                    + " / 10.0f + 1.0f) / 2.0f"
            );
            // the blend ignores one side outside 0..1, so skip its 16 octaves
            String low = this.variable("0.0f");
            this.code.append("if (").append(main).append(" < 1.0f) ").append(low).append(" = ")
                .append(this.legacy(noise.minLimitNoise, 16, noise.xzMultiplier, noise.yMultiplier, smear)).append(";\n");
            String high = this.variable("0.0f");
            this.code.append("if (").append(main).append(" > 0.0f) ").append(high).append(" = ")
                .append(this.legacy(noise.maxLimitNoise, 16, noise.xzMultiplier, noise.yMultiplier, smear)).append(";\n");
            return this.variable("lerp(clamp(" + main + ", 0.0f, 1.0f), " + low + " / 512.0f, " + high + " / 512.0f) / 128.0f");
        }

        private String legacy(final PerlinNoise noise, final int count, final double xzScale, final double yScale, final double smear) {
            int from = this.octaves.size();
            for (int i = 0; i < count; i++) {
                double pow = 1.0 / (1 << i);
                if (noise.getOctaveNoise(i) != null) {
                    this.octaves.add(new Octave(noise.getOctaveNoise(i), xzScale, yScale, pow, smear * pow, 1 << i));
                }
            }
            return "OCTAVES(" + from + ", " + this.octaves.size() + ")";
        }
    }
}
