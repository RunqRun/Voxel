package net.minecraft.world.level.levelgen;

import ca.spottedleaf.moonrise.patches.chunk_gen.noise.NoiseGradients;
import ca.spottedleaf.moonrise.patches.collisions.CollisionUtil;
import com.google.common.collect.MapMaker;
import com.mojang.logging.LogUtils;
import fork.voxel.VoxelConfig;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainer;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunctions;
import net.minecraft.world.level.levelgen.densityfunction.DensitySampler;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.densityfunction.ScopedDensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.generator.ConstantFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.GradientFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.SimpleDensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.BlendDensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.CacheFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.ClampFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.InterpolatedFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.IntervalSelectFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.RangeChoiceFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction;
import net.minecraft.world.level.levelgen.synth.BlendedNoise;
import net.minecraft.world.level.levelgen.synth.Noise;
import net.minecraft.world.level.levelgen.synth.NoiseStack;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import net.minecraft.world.level.levelgen.synth.SmearedPerlinNoise;
import org.jspecify.annotations.Nullable;
import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.slf4j.Logger;

import static org.lwjgl.opencl.CL10.*;

/**
 * Compiles a world's density functions to OpenCL and evaluates a whole chunk per dispatch:
 * kernel "corners" fills the cell corners of every interpolated function, kernel "blocks" interpolates them and decides each block:
 * density and aquifers (same steps as NoiseBasedAquifer.computeSubstance). Kernels "surface" and "carve" then apply the material rules,
 * which include the ore veins, and dig caves and canyons, see GpuSurface and GpuCarvers. The CPU only packs the result into the chunk.
 * gpu.terrain in voxel.yml enables it at startup, /voxel feature terrain on|off switches it while running.
 *
 * The CPU splits coordinates into lattice cell + fraction in double, like the noise classes do, and everything after that is float in both
 * places and done in the same order. A GPU failure throws instead of silently switching to the CPU.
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
    private final int points, blocks, interpolatorCount, cornerOctaves, aquiferCells;
    private final Octave[] octaves;
    private final DensitySampler[] flats;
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

    /** Null when the chunk has to be generated on the CPU, always so in a world with density functions the compiler does not know. */
    static @Nullable GpuDensity get(
        final RandomState state, final NoiseGeneratorSettings settings, final DensityVolume volume, final GpuSurface.@Nullable Input input
    ) {
        Optional<GpuDensity> program = PROGRAMS.get(state);
        if (program == null) {
            // Guava's weak map may run computeIfAbsent on several threads at once, so compile under a lock
            synchronized (PROGRAMS) {
                program = PROGRAMS.get(state);
                if (program == null) {
                    PROGRAMS.put(state, program = compile(state, settings, volume, input));
                }
            }
        }
        // chunks from before 1.18 that get new terrain below them have another height
        return program.filter(p -> p.minY == volume.minBlockY() && p.blocks == volume.size()).orElse(null);
    }

    private static Optional<GpuDensity> compile(
        final RandomState state, final NoiseGeneratorSettings settings, final DensityVolume volume, final GpuSurface.@Nullable Input input
    ) {
        Compiler compiler = new Compiler(state, settings);
        String blocks;
        try {
            blocks = compiler.blocks(settings, volume);
        } catch (UnsupportedOperationException e) {
            LOGGER.warn("[Voxel GPU] this world stays on the CPU, unsupported: {}", e.getMessage());
            return Optional.empty();
        }
        List<BlockState> palette = palette(settings);
        GpuSurface surface = null;
        String source = null;
        if (input != null) {
            int octaves = compiler.blockOctaves.size(), interpolators = compiler.interpolators.size();
            try {
                surface = new GpuSurface(input, state, settings, volume.minBlockY(), volume.sizeY(), compiler, palette);
                source = compiler.source(blocks + surface.source);
            } catch (UnsupportedOperationException e) {
                LOGGER.info("[Voxel GPU] the surface of this world is built on the CPU, unsupported: {}", e.getMessage());
                surface = null;
                compiler.blockOctaves.subList(octaves, compiler.blockOctaves.size()).clear();
                compiler.interpolators.subList(interpolators, compiler.interpolators.size()).clear();
                palette = palette(settings);
            }
        }
        if (source == null) {
            try {
                source = compiler.source(blocks);
            } catch (UnsupportedOperationException e) {
                LOGGER.warn("[Voxel GPU] this world stays on the CPU, unsupported: {}", e.getMessage());
                return Optional.empty();
            }
        }
        GpuDensity result = new GpuDensity(compiler, source, surface, palette, state, settings, volume);
        LOGGER.info("[Voxel GPU] compiled {} interpolated functions, {} noise octaves, surface on the {}", result.interpolatorCount, result.octaves.length, surface == null ? "CPU" : "GPU");
        return Optional.of(result);
    }

    private GpuDensity(
        final Compiler compiler, final String source, final @Nullable GpuSurface surface, final List<BlockState> palette, final RandomState state,
        final NoiseGeneratorSettings settings, final DensityVolume volume
    ) {
        this.surface = surface;
        this.states = palette.toArray(new BlockState[UPDATE]);
        this.cellWidth = compiler.cellWidth;
        this.cellHeight = compiler.cellHeight;
        this.cornersXZ = 16 / this.cellWidth + 1;
        this.cornersY = volume.sizeY() / this.cellHeight + 1;
        this.minY = volume.minBlockY();
        this.lavaBelow = lavaBelow(settings);
        this.points = this.cornersXZ * this.cornersY * this.cornersXZ;
        this.blocks = volume.size();
        this.interpolatorCount = compiler.interpolators.size();
        this.flats = compiler.flats.stream().map(state::getSampler).toArray(DensitySampler[]::new);
        this.cornerOctaves = compiler.cornerOctaves.size();
        List<Octave> all = new ArrayList<>(compiler.cornerOctaves);
        all.addAll(compiler.blockOctaves);
        this.octaves = all.toArray(Octave[]::new);
        int height = volume.sizeY();
        int minAquiferRow = Math.floorDiv(this.minY + 1, 12) - 1;
        this.aquiferCells = settings.aquifers().isPresent() ? 9 * (Math.floorDiv(this.minY + height, 12) + 2 - minAquiferRow) : 1;

        String options = String.format(
            "-DNXZ=%d -DNY=%d -DCW=%d -DCH=%d -DMIN_Y=%d -DPOINTS=%d -DHEIGHT=%d -DCORNER_OCTAVES=%d -DSEA_LEVEL=%d -DLAVA_BELOW=%d -DAQUIFERS=%d -DMIN_ROW=%d -DUSE_FMA=%d",
            this.cornersXZ, this.cornersY, this.cellWidth, this.cellHeight, this.minY, this.points, height, this.cornerOctaves,
            settings.seaLevel(), this.lavaBelow, settings.aquifers().isPresent() ? 1 : 0, minAquiferRow, NoiseGradients.USE_FMA ? 1 : 0
        );
        this.program = Device.build(source, options);

        // everything that does not depend on the chunk position is uploaded once
        int count = Math.max(1, this.octaves.length);
        ByteBuffer perm = MemoryUtil.memAlloc(count * 256);
        ByteBuffer weight = MemoryUtil.memAlloc(count * 4);
        int rows = Math.max(1, this.cornerOctaves * this.cornersY + (this.octaves.length - this.cornerOctaves) * height);
        ByteBuffer cells = MemoryUtil.memAlloc(rows * 4);
        ByteBuffer fracs = MemoryUtil.memAlloc(rows * 4);
        ByteBuffer fudged = MemoryUtil.memAlloc(rows * 4);
        int at = 0;
        for (int o = 0; o < this.octaves.length; o++) {
            Octave octave = this.octaves[o];
            perm.put(o * 256, octave.noise.perms);
            weight.putFloat(o * 4, octave.weight);
            boolean corner = o < this.cornerOctaves;
            for (int i = 0; i < (corner ? this.cornersY : height); i++, at += 4) {
                double original = (this.minY + i * (corner ? this.cellHeight : 1)) * octave.yScale;
                double y = PerlinNoise.wrap(original) + octave.noise.offsetY;
                int cell = Mth.floor(y);
                double yr = y - cell;
                double fudge = octave.noise instanceof SmearedPerlinNoise smeared ? smeared.computeFudgeY(original, yr) : 0.0;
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

    /** One code per block, x fastest, then z, then y. input is null to leave the surface to the CPU. The array is reused: valid until this thread's next call. */
    byte[] run(final NoiseChunk noiseChunk, final GpuSurface.@Nullable Input input) {
        return this.workers.get().run(noiseChunk, input);
    }

    /** Whether run() also builds the surface of this chunk. */
    boolean buildsSurface(final GpuSurface.@Nullable Input input) {
        return this.surface != null && input != null && GpuSurface.covers(input);
    }

    /** Block codes, the same numbers as in the kernel. */
    private static final int AIR = 1, FLUID = 2, LAVA = 3;
    /** Added to the code of a fluid block that has to be ticked once the chunk is loaded. */
    static final int UPDATE = 64;
    /** The part of a code that is the index of the block state. */
    private static final int CODE = 63;

    /** Block states by code. The surface rules append theirs. */
    private static List<BlockState> palette(final NoiseGeneratorSettings settings) {
        return new ArrayList<>(List.of(
            settings.defaultBlock(), Blocks.AIR.defaultBlockState(), settings.defaultFluid(), Blocks.LAVA.defaultBlockState()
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
            int[] counts = new int[CODE + 1];
            int updates = 0;
            for (int i = start; i < start + 4096; i++) {
                counts[blocks[i] & CODE]++;
                updates += blocks[i] >> 6;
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

    private static long verifiedChunks, wrongBlocks, wrongUpdates;
    private static final Map<String, Integer> WRONG = new java.util.TreeMap<>();

    /** Compares a chunk that the CPU has made with what the GPU made of it. */
    void verify(final ChunkAccess chunk, final byte[] expected) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int minX = chunk.getPos().getMinBlockX(), minZ = chunk.getPos().getMinBlockZ();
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
                wrongUpdates += updates.get(i) != ((expected[i] & UPDATE) != 0) ? 1 : 0;
                BlockState cpu = chunk.getBlockState(pos.set(minX + (i & 15), this.minY + (i >> 8), minZ + (i >> 4 & 15)));
                BlockState gpu = this.states[expected[i] & CODE];
                if (cpu != gpu) {
                    wrongBlocks++;
                    WRONG.merge(cpu.getBlock() + " -> " + gpu.getBlock(), 1, Integer::sum);
                }
            }
            if (++verifiedChunks % 500 == 0) {
                LOGGER.info("[Voxel GPU] verified {} finished chunks, {} wrong blocks {}, {} wrong updates", verifiedChunks, wrongBlocks, WRONG, wrongUpdates);
            }
        }
    }

    private static void check(final int code) {
        if (code != CL_SUCCESS) {
            throw new IllegalStateException("[Voxel GPU] OpenCL error " + code);
        }
    }

    /** One Perlin octave at a fixed frequency, which is part of the scales: weight * noise(wrap(block * scale) + offset). */
    private record Octave(PerlinNoise noise, double xzScale, double yScale, float weight) {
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
        private final FloatBuffer flat = MemoryUtil.memAllocFloat(Math.max(1, GpuDensity.this.flats.length * GpuDensity.this.cornersXZ * GpuDensity.this.cornersXZ));
        private final IntBuffer aquifer = MemoryUtil.memAllocInt(GpuDensity.this.aquiferCells * 4);
        private final Upload beard = new Upload(1024);
        private final GpuCarvers carvers = new GpuCarvers();
        private final Upload carverShapes = new Upload(16384);
        private final ByteBuffer result = MemoryUtil.memAlloc(GpuDensity.this.blocks);
        private final byte[] blocks = new byte[GpuDensity.this.blocks];
        private final long cellsBuffer = Device.buffer(this.cells.capacity());
        private final long fracsBuffer = Device.buffer(this.fracs.capacity());
        private final long flatBuffer = Device.buffer(this.flat.capacity());
        private final long cornersBuffer = Device.buffer(GpuDensity.this.interpolatorCount * GpuDensity.this.points);
        private final long aquiferBuffer = Device.buffer(this.aquifer.capacity());
        private final long resultBuffer = Device.buffer(GpuDensity.this.blocks / 4);

        private final IntBuffer levels = MemoryUtil.memAllocInt(256);
        private final long levelsBuffer = Device.buffer(256);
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
            for (long kernel : new long[] {this.surfaceKernel, this.carveKernel}) {
                if (kernel != 0L) {
                    args(
                        kernel, d.perms, d.weights, this.cellsBuffer, this.fracsBuffer, d.yCells, d.yFracs, d.yFudged,
                        this.biomesBuffer, this.levelsBuffer, this.cornersBuffer, this.resultBuffer
                    );
                }
            }
            if (this.carveKernel != 0L) {
                check(clSetKernelArg1p(this.carveKernel, 15, this.aquiferBuffer));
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

        private byte[] run(final NoiseChunk noiseChunk, final GpuSurface.@Nullable Input input) {
            GpuDensity d = GpuDensity.this;
            int blockX = noiseChunk.volume().minBlockX(), blockZ = noiseChunk.volume().minBlockZ();
            int n = d.cornersXZ;
            int at = 0;
            for (int o = 0; o < d.octaves.length; o++) {
                Octave octave = d.octaves[o];
                boolean corner = o < d.cornerOctaves;
                int count = corner ? n : 16, step = corner ? d.cellWidth : 1;
                for (int i = 0; i < count; i++) {
                    this.put(at + i, (blockX + i * step) * octave.xzScale, octave.noise.offsetX);
                    this.put(at + count + i, (blockZ + i * step) * octave.xzScale, octave.noise.offsetZ);
                }
                at += count * 2;
            }
            DensityVolume corners = new DensityVolume(n, 1, n, blockX, 0, blockZ, d.cellWidth, 1, d.cellWidth);
            for (int f = 0; f < d.flats.length; f++) {
                try (ScopedDensityBuffer values = d.flats[f].bind(noiseChunk.samplerContext()).sampleVolume(corners)) {
                    this.flat.put(f * n * n, values.values, 0, n * n);
                }
            }
            check(clEnqueueWriteBuffer(this.queue, this.cellsBuffer, false, 0, this.cells, null, null));
            check(clEnqueueWriteBuffer(this.queue, this.fracsBuffer, false, 0, this.fracs, null, null));
            check(clEnqueueWriteBuffer(this.queue, this.flatBuffer, false, 0, this.flat, null, null));
            try (MemoryStack stack = MemoryStack.stackPush()) {
                check(clEnqueueNDRangeKernel(this.queue, this.cornerKernel, 3, null, stack.pointers(n, d.cornersY, n), null, null, null));
            }
            check(clFlush(this.queue)); // the GPU starts on the noise while the CPU looks at the aquifers
            int skipAbove = 0;
            if (noiseChunk.aquifer() instanceof Aquifer.NoiseBasedAquifer noiseBased) {
                skipAbove = noiseBased.writeCells(this.aquifer, blockX, blockZ, Math.max(d.minY, d.lavaBelow), d.minY + d.blocks / 256 - 1);
                check(clEnqueueWriteBuffer(this.queue, this.aquiferBuffer, false, 0, this.aquifer, null, null));
            }
            int[] parts = noiseChunk.beardifier().gpuParts(blockX, blockZ);
            this.beard.start(parts.length).put(parts);
            check(clSetKernelArg1p(this.blockKernel, 9, this.beard.send(this.queue)));
            check(clSetKernelArg1i(this.blockKernel, 11, parts.length / 8));
            check(clSetKernelArg1i(this.blockKernel, 12, skipAbove));
            try (MemoryStack stack = MemoryStack.stackPush()) {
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
            input.surfaceLevels(this.levels);
            check(clEnqueueWriteBuffer(this.queue, this.levelsBuffer, false, 0, this.levels, null, null));
            for (long kernel : new long[] {this.surfaceKernel, this.carveKernel}) {
                check(clSetKernelArg1l(kernel, 11, never));
                check(clSetKernelArg1l(kernel, 12, always));
                check(clSetKernelArg1i(kernel, 13, blockX));
                check(clSetKernelArg1i(kernel, 14, blockZ));
            }
            try (MemoryStack stack = MemoryStack.stackPush()) {
                check(clEnqueueNDRangeKernel(this.queue, this.surfaceKernel, 2, null, stack.pointers(16, 16), null, null, null));
            }
        }

        /** Lets the vanilla code walk along the caves and canyons near the chunk, and digs what it found on the GPU. */
        private void carve(final GpuSurface.Input input, final int skipAbove) {
            this.carvers.reset(input.context());
            input.carvers().accept(this.carvers);
            if (this.carvers.count() == 0) {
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
    static final class Compiler {
        private static final String LIBRARY = """
            #pragma OPENCL FP_CONTRACT OFF
            #define P(i) ((int)p[(i) & 255])
            constant char GRAD[64] = {
                1,1,0,0, -1,1,0,0, 1,-1,0,0, -1,-1,0,0, 1,0,1,0, -1,0,1,0, 1,0,-1,0, -1,0,-1,0,
                0,1,1,0, 0,-1,1,0, 0,1,-1,0, 0,-1,-1,0, 1,1,0,0, 0,-1,1,0, -1,1,0,0, 0,-1,-1,0
            };
            float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
            float lerp(float a, float u, float v) { return u + a * (v - u); }
            // sums in the order of PerlinNoise.addToVolume; for single points, sampleAndLerp starts with x and y instead
            #if USE_FMA
            #define DOT(g, x, a, ya, b, zb) fma((float)g[b], zb, fma((float)g[a], ya, g[0] * (x)))
            #else
            #define DOT(g, x, a, ya, b, zb) ((g[0] * (x) + g[a] * (ya)) + g[b] * (zb))
            #endif
            float grad(bool point, int h, float x, float y, float z) {
                constant char *g = GRAD + (h & 15) * 4;
                return point ? DOT(g, x, 1, y, 2, z) : DOT(g, x, 2, z, 1, y);
            }
            float perlin(bool point, global const uchar *p, int X, int Y, int Z, float x, float y, float z, float yOriginal) {
                int x0 = P(X), x1 = P(X + 1);
                int a = P(x0 + Y) + Z, b = P(x0 + Y + 1) + Z, c = P(x1 + Y) + Z, d = P(x1 + Y + 1) + Z;
                float u = fade(x), v = fade(yOriginal), w = fade(z);
                return lerp(w,
                    lerp(v, lerp(u, grad(point, P(a), x, y, z), grad(point, P(c), x - 1, y, z)),
                            lerp(u, grad(point, P(b), x, y - 1, z), grad(point, P(d), x - 1, y - 1, z))),
                    lerp(v, lerp(u, grad(point, P(a + 1), x, y, z - 1), grad(point, P(c + 1), x - 1, y, z - 1)),
                            lerp(u, grad(point, P(b + 1), x, y - 1, z - 1), grad(point, P(d + 1), x - 1, y - 1, z - 1))));
            }
            float gradient(int y, int from, int low, int high, float value, float factor) { return value + (float)(clamp(y, low, high) - from) * factor; }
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
                    sum += weights[o] * perlin(false, perms + o * 256, cells[x], yCells[y], cells[z], fracs[x], yFudged[y], fracs[z], yFracs[y]);
                }
                return sum;
            }
            // octaves used per block: their tables follow the corner ones and have an entry for every block
            float block_octaves(int from, int to, int bx, int by, int bz, TABLES) {
                float sum = 0.0f;
                for (int o = CORNER_OCTAVES + from; o < CORNER_OCTAVES + to; o++) {
                    int x = CORNER_OCTAVES * 2 * NXZ + (o - CORNER_OCTAVES) * 32 + bx, z = x - bx + 16 + bz;
                    int y = CORNER_OCTAVES * NY + (o - CORNER_OCTAVES) * HEIGHT + by;
                    sum += weights[o] * perlin(true, perms + o * 256, cells[x], yCells[y], cells[z], fracs[x], yFudged[y], fracs[z], yFracs[y]);
                }
                return sum;
            }

            #define SOLID 0
            #define AIR 1
            #define FLUID 2
            #define LAVA 3
            #define UPDATE 64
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

        private final RandomState state;
        private final NoiseGeneratorSettings settings;
        /** The functions below the interpolation, in the order of kernel "corners". */
        private final List<DensityFunction> interpolators = new ArrayList<>();
        private final List<DensityFunction> flats = new ArrayList<>();
        /** Octaves used at the corners and per block. */
        private final List<Octave> cornerOctaves = new ArrayList<>(), blockOctaves = new ArrayList<>();
        private StringBuilder code = new StringBuilder();
        private boolean perBlock;
        private int cellWidth, cellHeight;
        private int variables;

        private Compiler(final RandomState state, final NoiseGeneratorSettings settings) {
            this.state = state;
            this.settings = settings;
        }

        /** The kernel "blocks" and what the surface needs of it. */
        private String blocks(final NoiseGeneratorSettings settings, final DensityVolume volume) {
            if (settings.aquifers().isPresent() && !settings.defaultFluid().is(Blocks.WATER)) {
                throw new UnsupportedOperationException("aquifers with " + settings.defaultFluid());
            }
            if (SharedConstants.DEBUG_AQUIFERS || SharedConstants.DEBUG_ORE_VEINS || SharedConstants.DEBUG_DISABLE_ORE_VEINS
                || SharedConstants.DEBUG_DISABLE_FLUID_GENERATION || SharedConstants.DEBUG_ENABLE_FARLANDS) {
                throw new UnsupportedOperationException("worldgen debug flags");
            }
            this.perBlock = true;
            String density = this.assign("density", settings.noiseRouter().finalDensity());
            if (this.interpolators.isEmpty() || volume.sizeX() != 16 || volume.sizeZ() != 16 || 16 % this.cellWidth != 0
                || volume.sizeY() % 16 != 0 || volume.sizeY() % this.cellHeight != 0 || Math.floorMod(volume.minBlockY(), 16) != 0
                || Math.floorMod(volume.minBlockY(), this.cellHeight) != 0) {
                throw new UnsupportedOperationException("cells of " + this.cellWidth + " x " + this.cellHeight + " blocks in " + volume);
            }
            String barrier = settings.aquifers().map(aquifers -> this.assign("barrier", aquifers.barrierNoise())).orElse("");
            return """
                // InterpolatedFunction.fillCell for one block, ky blocks above the corners at
                float corner(global const float *c, int i, int at, float fx, float fz, int ky) {
                    c += i * POINTS + at;
                    global const float *d = c + NXZ * NY;
                    float low = lerp(fx, lerp(fz, c[0], d[0]), lerp(fz, c[1], d[1]));
                    float high = lerp(fx, lerp(fz, c[NXZ], d[NXZ]), lerp(fz, c[NXZ + 1], d[NXZ + 1]));
                    float step = (high - low) * (1.0f / CH);
                    for (; ky > 0; ky--) low += step;
                    return low;
                }
                #define CELL int at = (z / CW * NY + y / CH) * NXZ + x / CW, ky = y % CH; float fx = (x % CW) * (1.0f / CW), fz = (z % CW) * (1.0f / CW)
                // NoiseBasedAquifer.computeSubstance: SOLID where the terrain stays
                int substance(
                    TABLES, global const float *in, global const int4 *aquifer, int skipAbove, float density, int x, int y, int z, int blockY
                ) {
                int code = density > 0.0f ? SOLID : global_fluid(blockY);
                #if AQUIFERS
                if (code != SOLID && code != LAVA && blockY <= skipAbove) {
                    CELL;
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
                """ + barrier + """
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
                    TABLES, global const float *in, global const int4 *aquifer, global const int8 *beard, global uchar *out, int beardParts, int skipAbove
                ) {
                int x = get_global_id(0), z = get_global_id(1), y = get_global_id(2), blockY = MIN_Y + y;
                CELL;
                float density = 0.0f, beardifier = 0.0f;
                for (int i = 0; i < beardParts; i++) beardifier += beard_part(beard[i], x, blockY, z);
                """ + density + """
                out[(y * 16 + z) * 16 + x] = substance(TABLE_ARGS, in, aquifer, skipAbove, density, x, y, z, blockY);
                }
                """;
        }

        /** The whole program, given the kernels that work on blocks: they decide which functions are needed at the corners. */
        private String source(final String kernels) {
            this.perBlock = false;
            this.code = new StringBuilder();
            this.flats.clear();
            this.cornerOctaves.clear();
            Map<DensityFunction, String> memo = new HashMap<>();
            for (int i = 0; i < this.interpolators.size(); i++) {
                String value = this.emit(this.interpolators.get(i), memo);
                this.code.append("out[").append(i).append(" * POINTS + point] = ").append(value).append(";\n");
            }
            return LIBRARY + """
                kernel void corners(TABLES, global const float *flat, global float *out) {
                int ix = get_global_id(0), iy = get_global_id(1), iz = get_global_id(2);
                int blockY = MIN_Y + iy * CH, point = (iz * NY + iy) * NXZ + ix;
                """ + this.code + "}\n" + kernels;
        }

        private static String literal(final float value) {
            return "(" + Float.toHexString(Math.clamp(value, -Float.MAX_VALUE, Float.MAX_VALUE)) + "f)";
        }

        private String variable(final String value) {
            String name = "v" + this.variables++;
            this.code.append("float ").append(name).append(" = ").append(value).append(";\n");
            return name;
        }

        /** The statement "target = f;" for one block. */
        String assign(final String target, final DensityFunction f) {
            this.code = new StringBuilder();
            this.assign(target, f, Map.of(), "%s");
            return this.code.toString();
        }

        /** Appends "target = f;" in its own scope: values computed inside are not visible outside. */
        private void assign(final String target, final DensityFunction f, final Map<DensityFunction, String> memo, final String format) {
            this.code.append("{\n");
            String value = this.emit(f, new HashMap<>(memo));
            this.code.append(target).append(" = ").append(String.format(format, value)).append(";\n}\n");
        }

        private String emit(DensityFunction f, final Map<DensityFunction, String> memo) {
            while (f instanceof DensityFunctions.HolderHolder(net.minecraft.core.Holder<DensityFunction> holder)) {
                f = holder.value();
            }
            String known = memo.get(f);
            if (known == null) {
                memo.put(f, known = this.emitNew(f, memo));
            }
            return known;
        }

        private String emitNew(final DensityFunction f, final Map<DensityFunction, String> memo) {
            if (f instanceof ConstantFunction constant) {
                return literal(constant.value());
            }
            if (!this.perBlock && (f.domainAxes() & DensityFunction.AXIS_Y) == 0) { // the CPU knows most of these from the biomes, so they are inputs
                int index = this.flats.indexOf(f);
                if (index < 0) {
                    index = this.flats.size();
                    this.flats.add(f);
                }
                return this.variable("flat[(" + index + " * NXZ + iz) * NXZ + ix]");
            }
            return switch (f) {
                case CacheFunction cache -> this.emit(cache.input(), memo);
                case BlendDensityFunction blend -> this.emit(blend.input(), memo); // chunks next to old terrain stay on the CPU
                case InterpolatedFunction interpolated -> this.interpolated(interpolated, memo);
                case SimpleDensityFunction simple when simple == SimpleDensityFunction.BEARDIFIER && this.perBlock -> "beardifier";
                case GradientFunction g when g.axis() == Direction.Axis.Y && g.tiling() == net.minecraft.world.level.levelgen.densityfunction.TilingMode.CLAMP_TO_EDGE ->
                    this.variable(
                        "gradient(blockY, " + g.fromCoordinate() + ", " + Math.min(g.fromCoordinate(), g.toCoordinate()) + ", "
                            + Math.max(g.fromCoordinate(), g.toCoordinate()) + ", " + literal(g.fromValue()) + ", "
                            + literal((g.toValue() - g.fromValue()) / (g.toCoordinate() - g.fromCoordinate())) + ")"
                    );
                case ClampFunction op -> this.variable("clamp(" + this.emit(op.input(), memo) + ", " + literal(op.min()) + ", " + literal(op.max()) + ")");
                case UnaryFunction op -> {
                    String v = this.emit(op.input(), memo);
                    yield this.variable(switch (op.type()) {
                        case ABS -> "fabs(" + v + ")";
                        case SQUARE -> v + " * " + v;
                        case CUBE -> v + " * " + v + " * " + v;
                        case SQRT -> "sqrt(" + v + ")";
                        case HALF_NEGATIVE -> v + " > 0.0f ? " + v + " : " + v + " * 0.5f";
                        case QUARTER_NEGATIVE -> v + " > 0.0f ? " + v + " : " + v + " * 0.25f";
                        case RECIPROCAL -> "1.0f / " + v;
                        case NEGATE -> "-" + v;
                        case SQUEEZE -> "squeeze(" + v + ")";
                        case LOG, SIGN -> throw new UnsupportedOperationException(op.type().id);
                    });
                }
                case BinaryFunction op -> this.binary(op, memo);
                case LerpFunction op -> {
                    String alpha = this.emit(op.alpha(), memo);
                    String first = this.emit(op.first(), memo);
                    String result = this.variable(first);
                    this.code.append("if (").append(alpha).append(" != 0.0f) ");
                    this.assign(result, op.second(), memo, alpha + " == 1.0f ? %1$s : lerp(" + alpha + ", " + first + ", %1$s)");
                    yield result;
                }
                case RangeChoiceFunction op -> {
                    String input = this.emit(op.input(), memo);
                    String result = this.variable("0.0f");
                    this.code.append("if (").append(input).append(" >= ").append(literal(op.minInclusive())).append(" && ")
                        .append(input).append(" < ").append(literal(op.maxExclusive())).append(") ");
                    this.assign(result, op.whenInRange(), memo, "%s");
                    this.code.append("else ");
                    this.assign(result, op.whenOutOfRange(), memo, "%s");
                    yield result;
                }
                case IntervalSelectFunction op -> {
                    String input = this.emit(op.input(), memo);
                    String result = this.variable("0.0f");
                    for (int i = 0; i < op.functions().size(); i++) {
                        if (i < op.thresholds().size()) {
                            this.code.append("if (").append(input).append(" < ").append(literal(op.thresholds().getFloat(i))).append(") ");
                        }
                        this.assign(result, op.functions().get(i), memo, "%s");
                        if (i < op.thresholds().size()) {
                            this.code.append("else ");
                        }
                    }
                    yield result;
                }
                case NoiseFunction op when op.shiftX().equals(DensityFunctions.zero()) && op.shiftY().equals(DensityFunctions.zero())
                    && op.shiftZ().equals(DensityFunctions.zero()) ->
                    this.variable(this.noise(this.state.getOrCreateNoise(op.noise().unwrapKey().orElseThrow()), op.xzScale(), op.yScale()));
                case BlendedNoise noise when !this.perBlock -> this.blended(noise);
                default -> throw new UnsupportedOperationException(f.getClass().getSimpleName() + (this.perBlock ? " per block" : ""));
            };
        }

        private String interpolated(final InterpolatedFunction f, final Map<DensityFunction, String> memo) {
            if (this.cellWidth == 0) {
                this.cellWidth = f.cellSizeXz();
                this.cellHeight = f.cellSizeY();
            }
            if (f.cellSizeXz() != this.cellWidth || f.cellSizeY() != this.cellHeight) {
                throw new UnsupportedOperationException("interpolation with different cell sizes");
            }
            if (!this.perBlock) { // at the corners there is nothing in between
                return this.emit(f.input(), memo);
            }
            int index = this.interpolators.indexOf(f.input());
            if (index < 0) {
                index = this.interpolators.size();
                this.interpolators.add(f.input());
            }
            return this.variable("corner(in, " + index + ", at, fx, fz, ky)");
        }

        private String binary(final BinaryFunction op, final Map<DensityFunction, String> memo) {
            String left = this.emit(op.left(), memo);
            if (op.right() instanceof ConstantFunction(float right) && op.type() == BinaryFunction.Type.DIV) {
                return this.variable(left + " * " + literal(1.0F / right));
            }
            String condition, format;
            switch (op.type()) {
                case MUL -> {
                    condition = left + " != 0.0f";
                    format = left + " * %s";
                }
                case MIN -> {
                    condition = left + " > " + literal(op.right().range().min());
                    format = "fmin(" + left + ", %s)";
                }
                case MAX -> {
                    condition = left + " < " + literal(op.right().range().max());
                    format = "fmax(" + left + ", %s)";
                }
                default -> {
                    String sign = op.type() == BinaryFunction.Type.ADD ? " + " : op.type() == BinaryFunction.Type.SUB ? " - " : " / ";
                    return this.variable(left + sign + this.emit(op.right(), memo));
                }
            }
            if (op.right() instanceof ConstantFunction) {
                return this.variable(String.format(format, this.emit(op.right(), memo)));
            }
            // the right side often is expensive and does not matter
            String result = this.variable(left);
            this.code.append("if (").append(condition).append(") ");
            this.assign(result, op.right(), memo, format);
            return result;
        }

        /** An expression for the noise at the current corner or block. */
        String noise(final Noise noise, final double xzScale, final double yScale) {
            if (!(noise instanceof NoiseStack stack)) {
                throw new UnsupportedOperationException(noise.getClass().getSimpleName());
            }
            List<Octave> octaves = this.perBlock ? this.blockOctaves : this.cornerOctaves;
            int from = octaves.size();
            for (NoiseStack.Layer layer : stack.layers) {
                if (!(layer.noise() instanceof PerlinNoise perlin)) {
                    throw new UnsupportedOperationException(layer.noise().getClass().getSimpleName());
                }
                octaves.add(new Octave(perlin, xzScale * layer.frequency(), yScale * layer.frequency(), layer.amplitude()));
            }
            return (this.perBlock ? "BLOCK_OCTAVES(" : "OCTAVES(") + from + ", " + octaves.size() + ")";
        }

        /** The same as BlendedNoise.compileSampler. */
        private String blended(final BlendedNoise noise) {
            RandomSource random = this.settings.useLegacyRandomSource() // like the CompileContext of RandomState
                ? new LegacyRandomSource(this.state.seed())
                : this.state.random.fromHashOf(BlendedNoise.NOISE_SEED);
            BlendedNoise.FbmSet noises = noise.createFbmSet(random);
            double xz = 684.412 * noise.xzScale(), y = 684.412 * noise.yScale();
            String choice = this.variable("clamp(" + this.noise(noises.mainNoise(), xz / noise.xzFactor(), y / noise.yFactor()) + " + 0.5f, 0.0f, 1.0f)");
            // the blend ignores one side at 0 and 1, so skip its 16 octaves
            String low = this.variable("0.0f");
            this.code.append("if (").append(choice).append(" < 1.0f) ").append(low).append(" = ").append(this.noise(noises.minLimitNoise(), xz, y)).append(";\n");
            String high = this.variable("0.0f");
            this.code.append("if (").append(choice).append(" > 0.0f) ").append(high).append(" = ").append(this.noise(noises.maxLimitNoise(), xz, y)).append(";\n");
            return this.variable(choice + " == 0.0f ? " + low + " : " + choice + " == 1.0f ? " + high + " : lerp(" + choice + ", " + low + ", " + high + ")");
        }
    }
}
