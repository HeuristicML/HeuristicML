#include "common.hpp"
#include "xwrt_cm.hpp"
#include "cm_v10.hpp"
#include <cstdio>
#include <cstring>

static const uint8_t MAGIC[4] = {'E', 'W', 'C', 'A'};

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s <enc|dec> <in> <out>\n", argv[0]);
        return 1;
    }
    if (std::strcmp(argv[1], "enc") == 0) {
        auto data = read_file(argv[2]);
        xwrt_cm::Config cfg;
        cfg.min_word_freq = 6;
        cfg.min_delim_freq = 5;
        cfg.min_mpunct_freq = 30;
        cfg.sort_rev = false;
        cfg.fold_sp_alpha = false;
        cfg.max_2b_override = xwrt_cm::N_2B;

        auto xres = xwrt_cm::encode_transform(data.data(), data.size(), cfg);
        int mem_level = (data.size() >= 5000000UL) ? 1 : 0;

        RawHeaderWriter hw;
        hw.bytes(MAGIC, 4);
        hw.u32((uint32_t)data.size());
        hw.u8(xres.enabled ? 1 : 0);

        if (!xres.enabled) {
            auto c_raw = cm_v10::encode(data, false, mem_level);
            hw.u32((uint32_t)c_raw.size());
            hw.bytes(c_raw.data(), c_raw.size());
        } else {
            hw.u8(xres.fold_sp_alpha);
            hw.u8(xres.sort_rev);

            auto c_dict = cm_v10::encode(xres.dict_bytes, false, 0);
            RangeEnc rmix; BinCnt mb;
            for (uint8_t b : xres.mix_bits) { rmix.enc_bit(b, mb.prob1()); mb.update(b, 4096); }
            rmix.finish();
            auto c_main = cm_v10::encode(xres.main_stream, true, mem_level);

            hw.u32((uint32_t)xres.mix_bits.size());
            hw.u32((uint32_t)c_dict.size());
            hw.u32((uint32_t)rmix.out.size());
            hw.u32((uint32_t)c_main.size());
            hw.bytes(c_dict.data(), c_dict.size());
            hw.bytes(rmix.out.data(), rmix.out.size());
            hw.bytes(c_main.data(), c_main.size());
        }
        write_file(argv[3], hw.buf.data(), hw.buf.size());
    } else if (std::strcmp(argv[1], "dec") == 0) {
        auto buf = read_file(argv[2]);
        RawHeaderReader hr(buf.data(), buf.size());
        for (int i = 0; i < 4; ++i) {
            if (hr.u8() != MAGIC[i]) { std::fprintf(stderr, "Bad archive magic\n"); return 1; }
        }
        uint32_t orig_size = hr.u32();
        uint8_t use_xwrt = hr.u8();
        if (!use_xwrt) {
            uint32_t c_sz = hr.u32();
            if (hr.pos + c_sz > buf.size()) { std::fprintf(stderr, "Truncated archive\n"); return 1; }
            auto raw = cm_v10::decode(buf.data() + hr.pos, c_sz);
            write_file(argv[3], raw.data(), raw.size());
        } else {
            bool fold_sp = hr.u8() != 0;
            bool sort_rev = hr.u8() != 0;
            uint32_t mix_len = hr.u32();
            uint32_t d_sz = hr.u32();
            uint32_t m_sz = hr.u32();
            uint32_t main_sz = hr.u32();
            if (hr.pos + (size_t)d_sz + m_sz + main_sz > buf.size()) {
                std::fprintf(stderr, "Truncated archive\n"); return 1;
            }
            const uint8_t* p_d = buf.data() + hr.pos; hr.pos += d_sz;
            const uint8_t* p_m = buf.data() + hr.pos; hr.pos += m_sz;
            const uint8_t* p_main = buf.data() + hr.pos; hr.pos += main_sz;

            auto dict_bytes = cm_v10::decode(p_d, d_sz);
            RangeDec rmix; rmix.init(p_m, m_sz); BinCnt mb;
            std::vector<uint8_t> mix_bits(mix_len);
            for (uint32_t i = 0; i < mix_len; ++i) {
                int b = rmix.dec_bit(mb.prob1());
                mix_bits[i] = (uint8_t)b;
                mb.update(b, 4096);
            }
            auto main_stream = cm_v10::decode(p_main, main_sz);
            auto raw = xwrt_cm::decode_transform(main_stream.data(), main_stream.size(),
                                                 dict_bytes.data(), dict_bytes.size(),
                                                 mix_bits.data(), mix_bits.size(),
                                                 orig_size, fold_sp, sort_rev);
            write_file(argv[3], raw.data(), raw.size());
        }
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", argv[1]);
        return 1;
    }
    return 0;
}
