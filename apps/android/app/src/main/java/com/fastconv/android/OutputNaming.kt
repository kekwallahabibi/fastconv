package com.fastconv.android

import com.fastconv.android.data.CollisionStrategy
import java.util.Locale

/**
 * Pure output-name resolution shared by the SAF tree and MediaStore writers.
 *
 * [CollisionStrategy.AUTO_NUMBER] keeps every document by appending
 * ` (1)`, ` (2)`, ... before the extension; [CollisionStrategy.OVERWRITE]
 * always keeps the requested name and lets the writer replace the target.
 */
object OutputNaming {
    /** How many numbered candidates are tried before giving up. */
    const val MAX_COLLISION_ATTEMPTS = 999

    /**
     * The name to write, or null when an auto-numbered name cannot be found
     * within [MAX_COLLISION_ATTEMPTS] (the writer turns that into an error
     * instead of silently dropping the output).
     */
    fun resolve(
        displayName: String,
        existingNames: Set<String>,
        strategy: CollisionStrategy,
    ): String? = resolveFolded(
        displayName = displayName,
        // FAT-style providers (external storage MediaStore) compare display
        // names case-insensitively, so "Photo.PNG" already occupies
        // "photo.png". Locale.ROOT keeps Turkish dotless-i out of the fold.
        existingLowercase = existingNames.mapTo(HashSet()) { it.lowercase(Locale.ROOT) },
        strategy = strategy,
    )

    /**
     * [resolve] for callers that already keep a folded set (batch writers):
     * the set is neither copied nor re-folded, so N frames stay O(N).
     */
    fun resolveFolded(
        displayName: String,
        existingLowercase: Set<String>,
        strategy: CollisionStrategy,
    ): String? {
        val name = displayName.takeIf { it.isNotBlank() } ?: return null
        return when (strategy) {
            CollisionStrategy.OVERWRITE -> name
            CollisionStrategy.AUTO_NUMBER -> {
                if (name.lowercase(Locale.ROOT) !in existingLowercase) {
                    name
                } else {
                    // Sequence: stop at the first free candidate instead of
                    // allocating all 999 numbered strings up front.
                    (1..MAX_COLLISION_ATTEMPTS)
                        .asSequence()
                        .map { index -> numbered(name, index) }
                        .firstOrNull { candidate ->
                            candidate.lowercase(Locale.ROOT) !in existingLowercase
                        }
                }
            }
        }
    }

    /** `photo.png` at index 2 becomes `photo (2).png`. */
    fun numbered(displayName: String, index: Int): String {
        require(index > 0) { "collision index starts at 1" }
        val dot = displayName.lastIndexOf('.')
        // A leading dot (".nomedia") is a hidden name, not an extension.
        if (dot <= 0) return "$displayName ($index)"
        val stem = displayName.substring(0, dot)
        val extension = displayName.substring(dot)
        return "$stem ($index)$extension"
    }
}
