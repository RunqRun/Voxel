package net.minecraft.world.level.levelgen;

import java.nio.IntBuffer;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;
import net.minecraft.core.HolderSet;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.CarvingMask;
import net.minecraft.world.level.levelgen.carver.CanyonWorldCarver;
import net.minecraft.world.level.levelgen.carver.CarverConfiguration;
import net.minecraft.world.level.levelgen.carver.CarvingContext;
import net.minecraft.world.level.levelgen.carver.CaveWorldCarver;
import net.minecraft.world.level.levelgen.carver.WorldCarver;

/**
 * Caves and canyons are chains of ellipsoids. The vanilla carvers still walk along them, because every step depends on the random numbers
 * before it, but when they get this instead of a real mask, WorldCarver.carveEllipsoid only writes down the ellipsoid. Kernel "carve" then
 * does the rest of that method: one work item goes through the ellipsoids in the same order for one column.
 */
public final class GpuCarvers extends CarvingMask {
    /** Ints per ellipsoid, see add() and the kernel. The width factors of the canyons follow after the last one. */
    private static final int SIZE = 16;

    private static final String KERNEL = """
        kernel void carve(
            TABLES, global const uchar *biomes, global uchar *out, ulong never, ulong always, int4 levels, int originX, int originZ,
            global const float *in, global const int4 *aquifer, global const int16 *shapes, int count, int skipAbove
        ) {
            int x = get_global_id(0), z = get_global_id(1);
            global const float *widths = (global const float *)(shapes + count);
            for (int i = 0; i < count; i++) {
                int16 s = shapes[i];
                if (x < s.s8 || x > s.s9 || z < s.sa || z > s.sb) continue;
                float4 shape = as_float4(s.s0123);
                float xd = (x + 0.5f - shape.x) / shape.w, zd = (z + 0.5f - shape.z) / shape.w, flat = xd * xd + zd * zd;
                if (flat >= 1.0f) continue;
                ulong replaceable = (ulong)(uint)s.sf << 32 | (uint)s.se;
                bool grass = false;
                for (int blockY = s.sd; blockY > s.sc; blockY--) {
                    int y = blockY - MIN_Y, block = (y * 16 + z) * 16 + x, old = out[block];
                    float yd = (blockY - 0.5f - shape.y) / as_float(s.s4);
                    if (s.s6 >= 0 ? flat * widths[s.s6 + blockY - s.s5 - 1] + yd * yd / 6.0f >= 1.0f : yd <= as_float(s.s5) || flat + yd * yd >= 1.0f) continue;
                    if (old & CARVED) continue;
                    out[block] = old | CARVED;
                    ulong bit = 1ul << (old & CODE);
                    grass = grass || (bit & GRASS) != 0;
                    if (!(bit & replaceable)) continue;
                    int code = blockY <= s.s7 ? LAVA : substance(TABLE_ARGS, in, aquifer, skipAbove, 0.0f, x, y, z, blockY);
                    if (code == SOLID) continue;
                    out[block] = code | (old & UPDATE) | CARVED;
                    if (!grass) continue;
                    old = out[block - 256];
                    if (!(1ul << (old & CODE) & DIRT)) continue;
                    int top = top_material(TABLE_ARGS, biomes, out, never, always, levels, originX, originZ, x, y - 1, z, code == AIR ? INT_MIN : blockY);
                    if (top >= 0) out[block - 256] = (old & ~CODE) | top;
                }
            }
        }
        """;

    private final BlockState[] states;
    private final Map<HolderSet<Block>, Long> replaceable = new IdentityHashMap<>();
    private int[] shapes = new int[SIZE * 512];
    private int[] widths = new int[0];
    private int count, widthCount, lastOffset;
    private float[] lastWidths;
    private boolean supported;

    /** states: block states by code. */
    GpuCarvers(final BlockState[] states) {
        super(0, 0);
        this.states = states;
    }

    static String kernel(final List<BlockState> palette) {
        BlockState[] states = palette.toArray(BlockState[]::new);
        return "#define GRASS " + codes(states, state -> state.is(Blocks.GRASS_BLOCK) || state.is(Blocks.MYCELIUM)) + "ul\n"
            + "#define DIRT " + codes(states, state -> state.is(Blocks.DIRT)) + "ul\n" + KERNEL;
    }

    private static String codes(final BlockState[] states, final Predicate<BlockState> test) {
        return "0x" + Long.toHexString(mask(states, test));
    }

    /** Bit n is set when the block with code n passes. */
    private static long mask(final BlockState[] states, final Predicate<BlockState> test) {
        long mask = 0L;
        for (int code = 0; code < states.length; code++) {
            mask |= states[code] != null && test.test(states[code]) ? 1L << code : 0L;
        }
        return mask;
    }

    void reset() {
        this.replaceable.clear();
        this.count = 0;
        this.widthCount = 0;
        this.lastWidths = null;
        this.supported = true;
    }

    /** False when a carver has been asked that works differently; the carver step then has to run on the CPU. */
    boolean supported() {
        return this.supported;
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

    /** Called by WorldCarver.carveEllipsoid. x and z are relative to the chunk, the bounds are the ones of its loops. */
    public void add(
        final WorldCarver<?> carver, final CarverConfiguration configuration, final boolean debug, final CarvingContext context,
        final WorldCarver.CarveSkipChecker skip, final double x, final double y, final double z, final double horizontalRadius, final double verticalRadius,
        final int minX, final int maxX, final int minZ, final int maxZ, final int minY, final int maxY
    ) {
        if (debug || carver.getClass() != CaveWorldCarver.class && carver.getClass() != CanyonWorldCarver.class) {
            this.supported = false;
        }
        if (!this.supported || minX > maxX || minZ > maxZ || minY >= maxY) {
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
                out[at + 5] = context.getMinGenY();
                out[at + 6] = this.widths(canyon.factors());
            }
            default -> throw new IllegalStateException("unexpected " + skip);
        }
        out[at + 7] = configuration.lavaLevel.resolveY(context);
        out[at + 8] = minX;
        out[at + 9] = maxX;
        out[at + 10] = minZ;
        out[at + 11] = maxZ;
        out[at + 12] = minY;
        out[at + 13] = maxY;
        long codes = this.replaceable.computeIfAbsent(configuration.replaceable, blocks -> mask(this.states, state -> state.is(blocks)));
        out[at + 14] = (int)codes;
        out[at + 15] = (int)(codes >>> 32);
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
