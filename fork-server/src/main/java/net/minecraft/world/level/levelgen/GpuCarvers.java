package net.minecraft.world.level.levelgen;

import java.nio.IntBuffer;
import java.util.Arrays;
import java.util.List;
import java.util.function.Predicate;
import net.minecraft.tags.BlockTags;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.CarverOutput;
import net.minecraft.world.level.levelgen.carver.CanyonWorldCarver;
import net.minecraft.world.level.levelgen.carver.CaveWorldCarver;
import net.minecraft.world.level.levelgen.carver.WorldCarver;

/**
 * Caves and canyons are chains of ellipsoids. The vanilla carvers still walk along them, because every step depends on the random numbers
 * before it, but when they get this instead of a mask, WorldCarver.carveEllipsoid only writes down the ellipsoid. Kernel "carve" then does
 * the rest: one work item marks what the ellipsoids reach in one column and digs it like NoiseBasedChunkGenerator.applyCarvingMask.
 */
public final class GpuCarvers implements CarverOutput {
    /** Ints per ellipsoid, see add() and the kernel. The width factors of the canyons follow after the last one. */
    private static final int SIZE = 16;

    private static final String KERNEL = """
        kernel void carve(
            TABLES, global const uchar *biomes, global const int *levels, global const float *in, global uchar *out, ulong never, ulong always,
            int originX, int originZ, global const int4 *aquifer, global const int16 *shapes, int count, int skipAbove
        ) {
            int x = get_global_id(0), z = get_global_id(1), top = -1;
            global const float *widths = (global const float *)(shapes + count);
            uint mask[HEIGHT / 32 + 1];
            for (int i = 0; i <= HEIGHT / 32; i++) mask[i] = 0;
            for (int i = 0; i < count; i++) {
                int16 s = shapes[i];
                if (x < s.s8 || x > s.s9 || z < s.sa || z > s.sb) continue;
                float4 shape = as_float4(s.s0123);
                float xd = (x + 0.5f - shape.x) / shape.w, zd = (z + 0.5f - shape.z) / shape.w, flat = xd * xd + zd * zd;
                if (flat >= 1.0f) continue;
                for (int blockY = s.sd; blockY > s.sc; blockY--) {
                    int y = blockY - MIN_Y;
                    float yd = (blockY - 0.5f - shape.y) / as_float(s.s4);
                    if (s.s6 >= 0 ? flat * widths[s.s6 + blockY - s.s5 - 1] + yd * yd / 6.0f >= 1.0f : yd <= as_float(s.s5) || flat + yd * yd >= 1.0f) continue;
                    mask[y >> 5] |= 1u << (y & 31);
                    top = max(top, y);
                }
            }
            bool grass = false;
            for (int y = top; y > 0; y--) {
                if (!(mask[y >> 5] >> (y & 31) & 1u)) {
                    grass = false;
                    continue;
                }
                int blockY = MIN_Y + y, block = (y * 16 + z) * 16 + x, old = out[block];
                ulong bit = 1ul << (old & CODE);
                if (bit & UNCARVABLE) continue;
                grass = grass || (bit & GRASS) != 0;
                int code = substance(TABLE_ARGS, in, aquifer, skipAbove, 0.0f, x, y, z, blockY);
                if (code == SOLID) continue;
                out[block] = code | (old & UPDATE);
                if (!grass) continue;
                old = out[block - 256];
                if (!(1ul << (old & CODE) & DIRT)) continue;
                int material = top_material(
                    TABLE_ARGS, biomes, levels, in, out, never, always, originX, originZ, x, y - 1, z, (code & CODE) == AIR ? INT_MIN : blockY
                );
                if (material >= 0) out[block - 256] = (old & ~CODE) | material;
            }
        }
        """;

    private int[] shapes = new int[SIZE * 512];
    private int[] widths = new int[0];
    private int count, widthCount, lastOffset;
    private float[] lastWidths;
    private int minY, maxY;

    static String kernel(final List<BlockState> palette) {
        return "#define GRASS " + codes(palette, state -> state.is(Blocks.GRASS_BLOCK) || state.is(Blocks.MYCELIUM)) + "ul\n"
            + "#define DIRT " + codes(palette, state -> state.is(Blocks.DIRT)) + "ul\n"
            + "#define UNCARVABLE " + codes(palette, state -> state.is(BlockTags.UNCARVABLE)) + "ul\n" + KERNEL;
    }

    /** Bit n is set when the block with code n passes. */
    private static String codes(final List<BlockState> palette, final Predicate<BlockState> test) {
        long mask = 0L;
        for (int code = 0; code < palette.size(); code++) {
            mask |= test.test(palette.get(code)) ? 1L << code : 0L;
        }
        return "0x" + Long.toHexString(mask);
    }

    /** The bounds are the ones of NoiseBasedChunkGenerator.generateCarvers for a new chunk. */
    void reset(final WorldGenerationContext context) {
        this.count = 0;
        this.widthCount = 0;
        this.lastWidths = null;
        this.minY = context.getMinGenY() + 1;
        this.maxY = context.getMinGenY() + context.getGenDepth() - 1 - 7;
    }

    int count() {
        return this.count;
    }

    int size() {
        return this.count * SIZE + this.widthCount;
    }

    void write(final IntBuffer out) {
        out.put(this.shapes, 0, this.count * SIZE).put(this.widths, 0, this.widthCount);
    }

    @Override
    public void carve(final int x, final int y, final int z) {
        throw new UnsupportedOperationException("[Voxel GPU] only carvers that use WorldCarver.carveEllipsoid can run on the GPU");
    }

    @Override
    public int minY() {
        return this.minY;
    }

    @Override
    public int maxY() {
        return this.maxY;
    }

    /** Called by WorldCarver.carveEllipsoid. x and z are relative to the chunk, the bounds are the ones of its loops. */
    public void add(
        final WorldCarver.CarveSkipChecker skip, final double x, final double y, final double z, final double horizontalRadius, final double verticalRadius,
        final int minX, final int maxX, final int minZ, final int maxZ, final int minY, final int maxY
    ) {
        if (minX > maxX || minZ > maxZ || minY >= maxY) {
            return;
        }
        int at = this.count++ * SIZE;
        if (at == this.shapes.length) {
            this.shapes = Arrays.copyOf(this.shapes, at * 2);
        }
        int[] out = this.shapes;
        out[at] = Float.floatToRawIntBits((float)x);
        out[at + 1] = Float.floatToRawIntBits((float)y);
        out[at + 2] = Float.floatToRawIntBits((float)z);
        out[at + 3] = Float.floatToRawIntBits((float)horizontalRadius);
        out[at + 4] = Float.floatToRawIntBits((float)verticalRadius);
        // a cave has its floor in 5 and -1 in 6, a canyon the lowest height in 5 and its width factors from 6 on
        switch (skip) {
            case CaveWorldCarver.Floor floor -> {
                out[at + 5] = Float.floatToRawIntBits((float)floor.level());
                out[at + 6] = -1;
            }
            case CanyonWorldCarver.Widths canyon -> {
                out[at + 5] = canyon.minY();
                out[at + 6] = this.widths(canyon.factors());
            }
            default -> throw new UnsupportedOperationException("[Voxel GPU] unknown carver shape " + skip);
        }
        out[at + 8] = minX;
        out[at + 9] = maxX;
        out[at + 10] = minZ;
        out[at + 11] = maxZ;
        out[at + 12] = minY;
        out[at + 13] = maxY;
    }

    private int widths(final float[] factors) {
        if (factors != this.lastWidths) {
            this.lastWidths = factors;
            this.lastOffset = this.widthCount;
            this.widthCount += factors.length;
            if (this.widthCount > this.widths.length) {
                this.widths = Arrays.copyOf(this.widths, this.widthCount * 2);
            }
            for (int i = 0; i < factors.length; i++) {
                this.widths[this.lastOffset + i] = Float.floatToRawIntBits(factors[i]);
            }
        }
        return this.lastOffset;
    }
}
