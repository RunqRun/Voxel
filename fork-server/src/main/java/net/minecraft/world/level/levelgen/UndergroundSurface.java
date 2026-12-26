package net.minecraft.world.level.levelgen;

import ca.spottedleaf.moonrise.patches.collisions.CollisionUtil;
import java.util.List;
import net.minecraft.util.BitStorage;
import net.minecraft.util.Mth;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainer;

/**
 * Applies the surface rules below the preliminary surface a section at a time. Only bedrock and deepslate are left down there,
 * and they depend on nothing but the position, so asking every rule about every stone block is wasted time.
 */
final class UndergroundSurface {
    /** Places state where the gradient is true, or where it is false when inverted. */
    record Rule(BlockState state, int trueAtAndBelow, int falseAtAndAbove, PositionalRandomFactory random, boolean inverted) {
        private boolean applies(final int x, final int y, final int z) {
            boolean result = y <= this.trueAtAndBelow
                || y < this.falseAtAndAbove
                    && this.random.at(x, y, z).nextFloat() < Mth.map((double)y, this.trueAtAndBelow, this.falseAtAndAbove, 1.0, 0.0);
            return result != this.inverted;
        }

        private boolean sameInAll(final int minY, final int maxY) {
            return maxY <= this.trueAtAndBelow || minY >= this.falseAtAndAbove && minY > this.trueAtAndBelow; // both can be the same y
        }
    }

    private UndergroundSurface() {
    }

    /** Whether replacing from by to changes nothing but the block: no heightmap, fluid, ticking or collision bookkeeping. */
    static boolean interchangeable(final BlockState from, final BlockState to) {
        return plain(from) && plain(to);
    }

    private static boolean plain(final BlockState state) {
        return state.blocksMotion() && state.getFluidState().isEmpty() && !state.isRandomlyTicking() && !CollisionUtil.isSpecialCollidingBlock(state);
    }

    /** minSurface: per column (z * 16 + x) the lowest y that has already been handled by the normal rules. */
    static void apply(final ChunkAccess chunk, final List<Rule> rules, final BlockState defaultBlock, final int[] minSurface) {
        int lowest = Integer.MAX_VALUE, highest = Integer.MIN_VALUE;
        for (int y : minSurface) {
            lowest = Math.min(lowest, y);
            highest = Math.max(highest, y);
        }
        int minX = chunk.getPos().getMinBlockX(), minZ = chunk.getPos().getMinBlockZ();
        for (int minY = chunk.getMinY(); minY < highest && minY <= chunk.getMaxY(); minY += 16) {
            LevelChunkSection section = chunk.getSection(chunk.getSectionIndex(minY));
            if (section.hasOnlyAir() || !section.maybeHas(state -> state == defaultBlock)) {
                continue;
            }
            Rule first = null; // the only rule that can apply here
            boolean uniform = true;
            for (Rule rule : rules) {
                uniform = rule.sameInAll(minY, minY + 15);
                if (!uniform || rule.applies(minX, minY, minZ)) {
                    first = rule;
                    break;
                }
            }
            if (first == null) {
                continue;
            }
            if (uniform && minY + 15 < lowest) {
                replace(section.getStates(), defaultBlock, first.state);
                continue;
            }
            for (int i = 0; i < 4096; i++) {
                int x = i & 15, y = minY + (i >> 8), z = i >> 4 & 15;
                if (y >= minSurface[i & 255] || section.getBlockState(x, y & 15, z) != defaultBlock) {
                    continue;
                }
                for (Rule rule : rules) {
                    if (rule.applies(minX + x, y, minZ + z)) {
                        section.setBlockState(x, y & 15, z, rule.state, false);
                        break;
                    }
                }
            }
        }
    }

    private static void replace(final PalettedContainer<BlockState> states, final BlockState from, final BlockState to) {
        int toId = states.data.palette().idFor(to, states); // may replace the palette, so look up "from" afterwards
        int fromId = states.data.palette().idFor(from, states);
        BitStorage storage = states.data.storage();
        for (int i = 0; i < 4096; i++) {
            if (storage.get(i) == fromId) {
                storage.set(i, toId);
            }
        }
    }
}
