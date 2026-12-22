#pragma once

enum class H200AttentionMode : unsigned char {
    SplitFp8,
    OrderedFp8,
    OrderedBf16
};

struct H200PageGroup {
    static constexpr int kMaxTables = 64;
    static constexpr unsigned kPackedBytes = 140u * 1024u * 1024u;
    const void* tables[kMaxTables];
    int width;
    int count;
    void* packed = nullptr;
    unsigned packed_bytes = 0;
    bool identity;
    H200AttentionMode mode = H200AttentionMode::SplitFp8;

    H200PageGroup(const void* first, int rows = 1)
        : tables{first}, width(rows), count(1), identity(false) {}

    int rows() const {
        return width * count;
    }

    bool valid(int n) const {
        if (count < 1 || count > kMaxTables || width < 1 || width > n / count || rows() != n) {
            return false;
        }
        for (int i = 0; i < count; ++i) {
            if (!tables[i]) return false;
        }
        return true;
    }

    template <class PageAt>
    static H200PageGroup gather(int available, int cap, PageAt at) {
        H200PageGroup group(at(0));
        while (group.width < available && at(group.width) == group.tables[0]) {
            ++group.width;
        }
        if (group.width > cap) return group;
        while (group.count < kMaxTables && group.rows() + group.width <= available) {
            const int start = group.rows();
            const void* next = at(start);
            int end = start + 1;
            while (end < available && at(end) == next) ++end;
            if (end - start != group.width) break;
            group.tables[group.count++] = next;
        }
        return group;
    }
};
