#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace safe_torch_checkpoint {

struct Tensor {
    std::string storage_key;
    std::size_t storage_size = 0;
    std::size_t storage_offset = 0;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> strides;
};

struct TensorData {
    std::vector<std::size_t> shape;
    std::vector<float> values;
};

struct Value {
    enum class Kind {
        Mark,
        None,
        Boolean,
        Integer,
        Float,
        String,
        Global,
        Tuple,
        Dictionary,
        Storage,
        Tensor,
        Namespace,
    };

    Kind kind = Kind::None;
    bool boolean = false;
    std::int64_t integer = 0;
    double floating = 0.0;
    std::string text;
    std::size_t storage_size = 0;
    std::size_t storage_offset = 0;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> strides;
    std::vector<Value> items;
    std::map<std::string, Value> dictionary;
};

inline std::uint16_t read_u16_le(const std::vector<std::uint8_t>& bytes, std::size_t at) {
    if (at > bytes.size() || bytes.size() - at < 2) {
        throw std::runtime_error("truncated PyTorch ZIP field");
    }
    return static_cast<std::uint16_t>(bytes[at]) |
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(bytes[at + 1]) << 8U);
}

inline std::uint32_t read_u32_le(const std::vector<std::uint8_t>& bytes, std::size_t at) {
    if (at > bytes.size() || bytes.size() - at < 4) {
        throw std::runtime_error("truncated PyTorch ZIP field");
    }
    return static_cast<std::uint32_t>(bytes[at]) |
        (static_cast<std::uint32_t>(bytes[at + 1]) << 8U) |
        (static_cast<std::uint32_t>(bytes[at + 2]) << 16U) |
        (static_cast<std::uint32_t>(bytes[at + 3]) << 24U);
}

inline std::uint64_t read_u64_le(const std::vector<std::uint8_t>& bytes, std::size_t at) {
    return static_cast<std::uint64_t>(read_u32_le(bytes, at)) |
        (static_cast<std::uint64_t>(read_u32_le(bytes, at + 4)) << 32U);
}

inline std::uint32_t crc32(std::string_view bytes) {
    std::uint32_t crc = 0xffffffffU;
    for (const unsigned char byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (0xedb88320U & mask);
        }
    }
    return ~crc;
}

inline std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("cannot open PyTorch checkpoint: " + path.string());
    }
    const std::streamoff length = input.tellg();
    constexpr std::uint64_t maximum_file_size = 64U * 1024U * 1024U;
    if (length < 0 || static_cast<std::uint64_t>(length) > maximum_file_size) {
        throw std::runtime_error("PyTorch checkpoint exceeds the 64 MiB input limit");
    }
    input.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
    if (!bytes.empty()) {
        input.read(reinterpret_cast<char*>(bytes.data()), length);
    }
    if (!input) {
        throw std::runtime_error("failed reading PyTorch checkpoint: " + path.string());
    }
    return bytes;
}

struct ZipEntry {
    std::string name;
    std::size_t data_offset = 0;
    std::size_t size = 0;
    std::uint32_t checksum = 0;
};

inline std::map<std::string, std::vector<std::uint8_t>> read_stored_torch_zip(
    const std::vector<std::uint8_t>& archive) {
    if (archive.size() < 22) {
        throw std::runtime_error("PyTorch checkpoint is not a ZIP archive");
    }
    const std::size_t search_start = archive.size() > 22U + 65535U
        ? archive.size() - 22U - 65535U : 0U;
    std::size_t end_record = std::string::npos;
    for (std::size_t cursor = archive.size() - 22U;; --cursor) {
        if (read_u32_le(archive, cursor) == 0x06054b50U) {
            end_record = cursor;
            break;
        }
        if (cursor == search_start) break;
    }
    if (end_record == std::string::npos) {
        throw std::runtime_error("PyTorch ZIP is missing its end-of-central-directory record");
    }
    const std::uint16_t comment_length = read_u16_le(archive, end_record + 20U);
    if (end_record + 22U + comment_length != archive.size() ||
        read_u16_le(archive, end_record + 4U) != 0 ||
        read_u16_le(archive, end_record + 6U) != 0 ||
        read_u16_le(archive, end_record + 8U) != read_u16_le(archive, end_record + 10U)) {
        throw std::runtime_error("multi-disk or malformed PyTorch ZIP is unsupported");
    }
    const std::uint16_t entry_count = read_u16_le(archive, end_record + 10U);
    const std::uint32_t directory_size = read_u32_le(archive, end_record + 12U);
    const std::uint32_t directory_offset = read_u32_le(archive, end_record + 16U);
    if (entry_count == 0 || entry_count > 256 ||
        directory_offset > archive.size() ||
        directory_size > archive.size() - directory_offset ||
        static_cast<std::size_t>(directory_offset) + directory_size > end_record ||
        end_record - (static_cast<std::size_t>(directory_offset) + directory_size) > 1024U * 1024U) {
        throw std::runtime_error("invalid PyTorch ZIP central directory");
    }

    std::vector<ZipEntry> entries;
    entries.reserve(entry_count);
    std::set<std::string> names;
    std::size_t cursor = directory_offset;
    std::size_t total_size = 0;
    for (std::uint16_t index = 0; index < entry_count; ++index) {
        if (read_u32_le(archive, cursor) != 0x02014b50U) {
            throw std::runtime_error("invalid PyTorch ZIP central-directory entry");
        }
        const std::uint16_t flags = read_u16_le(archive, cursor + 8U);
        const std::uint16_t method = read_u16_le(archive, cursor + 10U);
        const std::uint32_t checksum = read_u32_le(archive, cursor + 16U);
        const std::uint32_t compressed_size = read_u32_le(archive, cursor + 20U);
        const std::uint32_t uncompressed_size = read_u32_le(archive, cursor + 24U);
        const std::uint16_t name_length = read_u16_le(archive, cursor + 28U);
        const std::uint16_t extra_length = read_u16_le(archive, cursor + 30U);
        const std::uint16_t entry_comment_length = read_u16_le(archive, cursor + 32U);
        const std::uint16_t disk_number = read_u16_le(archive, cursor + 34U);
        const std::uint32_t local_offset = read_u32_le(archive, cursor + 42U);
        const std::size_t full_length = 46U + name_length + extra_length + entry_comment_length;
        if (full_length > archive.size() - cursor || name_length == 0 ||
            (flags & ~0x0808U) != 0 || method != 0 || compressed_size != uncompressed_size ||
            disk_number != 0 || compressed_size == 0xffffffffU ||
            uncompressed_size == 0xffffffffU || local_offset == 0xffffffffU) {
            throw std::runtime_error("unsupported or malformed PyTorch ZIP entry");
        }
        const std::string name(
            reinterpret_cast<const char*>(archive.data() + cursor + 46U), name_length);
        if (name.front() == '/' || name.find('\\') != std::string::npos ||
            name.find("../") != std::string::npos || name == ".." ||
            !names.insert(name).second) {
            throw std::runtime_error("unsafe or duplicate PyTorch ZIP path");
        }
        if (uncompressed_size > 32U * 1024U * 1024U ||
            total_size > 32U * 1024U * 1024U - uncompressed_size) {
            throw std::runtime_error("PyTorch ZIP exceeds the 32 MiB expanded-data limit");
        }
        total_size += uncompressed_size;

        const std::size_t local = local_offset;
        if (read_u32_le(archive, local) != 0x04034b50U) {
            throw std::runtime_error("invalid PyTorch ZIP local-file header");
        }
        const std::uint16_t local_flags = read_u16_le(archive, local + 6U);
        const std::uint16_t local_method = read_u16_le(archive, local + 8U);
        const std::uint16_t local_name_length = read_u16_le(archive, local + 26U);
        const std::uint16_t local_extra_length = read_u16_le(archive, local + 28U);
        const std::size_t local_data = local + 30U + local_name_length + local_extra_length;
        if (local_data > directory_offset ||
            compressed_size > static_cast<std::size_t>(directory_offset) - local_data ||
            local_flags != flags || local_method != method || local_name_length != name_length ||
            std::string(reinterpret_cast<const char*>(archive.data() + local + 30U),
                        local_name_length) != name) {
            throw std::runtime_error("PyTorch ZIP local header does not match the directory");
        }
        if ((flags & 0x0008U) == 0 &&
            (read_u32_le(archive, local + 14U) != checksum ||
             read_u32_le(archive, local + 18U) != compressed_size ||
             read_u32_le(archive, local + 22U) != uncompressed_size)) {
            throw std::runtime_error("PyTorch ZIP local sizes/checksum disagree");
        }
        const std::string_view data(
            reinterpret_cast<const char*>(archive.data() + local_data), uncompressed_size);
        if (crc32(data) != checksum) {
            throw std::runtime_error("PyTorch ZIP entry failed its CRC32 check");
        }
        entries.push_back({name, local_data, uncompressed_size, checksum});
        cursor += full_length;
    }
    if (cursor != static_cast<std::size_t>(directory_offset) + directory_size) {
        throw std::runtime_error("PyTorch ZIP central directory has trailing records");
    }

    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    for (const ZipEntry& entry : entries) {
        ranges.emplace_back(entry.data_offset, entry.data_offset + entry.size);
    }
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t index = 1; index < ranges.size(); ++index) {
        if (ranges[index].first < ranges[index - 1].second) {
            throw std::runtime_error("overlapping PyTorch ZIP data entries");
        }
    }

    std::map<std::string, std::vector<std::uint8_t>> files;
    for (const ZipEntry& entry : entries) {
        files.emplace(entry.name, std::vector<std::uint8_t>(
            archive.begin() + static_cast<std::ptrdiff_t>(entry.data_offset),
            archive.begin() + static_cast<std::ptrdiff_t>(entry.data_offset + entry.size)));
    }
    return files;
}

class PickleReader final {
public:
    explicit PickleReader(std::string_view bytes) : bytes_(bytes) {}

    Value parse() {
        if (byte() != 0x80U || byte() != 2U) {
            throw std::runtime_error("only PyTorch pickle protocol 2 is supported");
        }
        std::size_t operation_count = 0;
        while (position_ < bytes_.size() && ++operation_count <= 100000U) {
            const std::uint8_t opcode = byte();
            switch (opcode) {
            case '.': {
                if (stack_.size() != 1 || stack_.back().kind == Value::Kind::Mark ||
                    position_ != bytes_.size()) {
                    throw std::runtime_error("malformed PyTorch pickle STOP state");
                }
                return stack_.back();
            }
            case '(':
                push(Value::Kind::Mark);
                break;
            case '}':
                push(Value::Kind::Dictionary);
                break;
            case ')':
                push(Value::Kind::Tuple);
                break;
            case 'N':
                push(Value::Kind::None);
                break;
            case 0x89U:
            case 0x88U: {
                Value value;
                value.kind = Value::Kind::Boolean;
                value.boolean = opcode == 0x88U;
                stack_.push_back(std::move(value));
                break;
            }
            case 'K': {
                Value value;
                value.kind = Value::Kind::Integer;
                value.integer = byte();
                stack_.push_back(std::move(value));
                break;
            }
            case 'M': {
                Value value;
                value.kind = Value::Kind::Integer;
                value.integer = read_u16();
                stack_.push_back(std::move(value));
                break;
            }
            case 'J': {
                Value value;
                value.kind = Value::Kind::Integer;
                value.integer = std::bit_cast<std::int32_t>(read_u32());
                stack_.push_back(std::move(value));
                break;
            }
            case 'G': {
                Value value;
                value.kind = Value::Kind::Float;
                value.floating = std::bit_cast<double>(read_u64_be());
                stack_.push_back(std::move(value));
                break;
            }
            case 'X':
                push_string(read_string(read_u32()));
                break;
            case 'c': {
                const std::string module = read_line();
                const std::string name = read_line();
                Value value;
                value.kind = Value::Kind::Global;
                value.text = module + " " + name;
                if (value.text != "collections OrderedDict" &&
                    value.text != "torch._utils _rebuild_tensor_v2" &&
                    value.text != "torch FloatStorage" &&
                    value.text != "argparse Namespace") {
                    throw std::runtime_error("unsupported PyTorch pickle global: " + value.text);
                }
                stack_.push_back(std::move(value));
                break;
            }
            case 'q':
                memoize(byte());
                break;
            case 'r':
                memoize(read_u32());
                break;
            case 'h':
                memo_get(byte());
                break;
            case 'j':
                memo_get(read_u32());
                break;
            case 't':
                make_tuple_from_mark();
                break;
            case 0x85U:
                make_tuple(1);
                break;
            case 0x86U:
                make_tuple(2);
                break;
            case 0x87U:
                make_tuple(3);
                break;
            case 'R':
                reduce();
                break;
            case 'Q':
                persistent_id();
                break;
            case 's':
                set_item();
                break;
            case 'u':
                set_items_from_mark();
                break;
            case 0x81U:
                new_object();
                break;
            case 'b':
                build_object();
                break;
            default:
                throw std::runtime_error("unsupported PyTorch pickle opcode " +
                                         std::to_string(opcode));
            }
            if (stack_.size() > 8192U || memo_.size() > 10000U) {
                throw std::runtime_error("PyTorch pickle exceeds parser limits");
            }
        }
        throw std::runtime_error("PyTorch pickle is truncated or too complex");
    }

private:
    std::uint8_t byte() {
        if (position_ >= bytes_.size()) {
            throw std::runtime_error("truncated PyTorch pickle");
        }
        return static_cast<std::uint8_t>(bytes_[position_++]);
    }

    std::uint16_t read_u16() {
        const std::uint16_t low = byte();
        return static_cast<std::uint16_t>(low |
            (static_cast<std::uint16_t>(byte()) << 8U));
    }

    std::uint32_t read_u32() {
        std::uint32_t result = 0;
        for (unsigned int shift = 0; shift < 32; shift += 8) {
            result |= static_cast<std::uint32_t>(byte()) << shift;
        }
        return result;
    }

    std::uint64_t read_u64_be() {
        std::uint64_t result = 0;
        for (int index = 0; index < 8; ++index) {
            result = (result << 8U) | byte();
        }
        return result;
    }

    std::string read_string(std::uint32_t length) {
        constexpr std::uint32_t maximum_string_length = 65536U;
        if (length > maximum_string_length || length > bytes_.size() - position_) {
            throw std::runtime_error("invalid or oversized PyTorch pickle string");
        }
        std::string result(bytes_.substr(position_, length));
        position_ += length;
        return result;
    }

    std::string read_line() {
        const std::size_t end = bytes_.find('\n', position_);
        if (end == std::string_view::npos || end - position_ > 4096U) {
            throw std::runtime_error("invalid PyTorch pickle GLOBAL name");
        }
        const std::string result(bytes_.substr(position_, end - position_));
        position_ = end + 1U;
        return result;
    }

    void push(Value::Kind kind) {
        Value value;
        value.kind = kind;
        stack_.push_back(std::move(value));
    }

    void push_string(std::string text) {
        Value value;
        value.kind = Value::Kind::String;
        value.text = std::move(text);
        stack_.push_back(std::move(value));
    }

    void memoize(std::uint32_t index) {
        if (stack_.empty() || index > 10000U) {
            throw std::runtime_error("invalid PyTorch pickle memo write");
        }
        memo_.insert_or_assign(index, stack_.back());
    }

    void memo_get(std::uint32_t index) {
        const auto found = memo_.find(index);
        if (found == memo_.end()) {
            throw std::runtime_error("invalid PyTorch pickle memo reference");
        }
        stack_.push_back(found->second);
    }

    std::size_t find_mark() const {
        for (std::size_t index = stack_.size(); index > 0; --index) {
            if (stack_[index - 1U].kind == Value::Kind::Mark) {
                return index - 1U;
            }
        }
        throw std::runtime_error("PyTorch pickle MARK is missing");
    }

    void make_tuple_from_mark() {
        const std::size_t mark = find_mark();
        Value tuple;
        tuple.kind = Value::Kind::Tuple;
        tuple.items.assign(stack_.begin() + static_cast<std::ptrdiff_t>(mark + 1U), stack_.end());
        stack_.resize(mark);
        stack_.push_back(std::move(tuple));
    }

    void make_tuple(std::size_t count) {
        if (stack_.size() < count) {
            throw std::runtime_error("truncated PyTorch pickle tuple");
        }
        Value tuple;
        tuple.kind = Value::Kind::Tuple;
        const std::size_t first = stack_.size() - count;
        tuple.items.assign(stack_.begin() + static_cast<std::ptrdiff_t>(first), stack_.end());
        stack_.resize(first);
        stack_.push_back(std::move(tuple));
    }

    static std::size_t positive_size(const Value& value, std::string_view field) {
        if (value.kind != Value::Kind::Integer || value.integer < 0 ||
            static_cast<std::uint64_t>(value.integer) >
                static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("invalid PyTorch tensor " + std::string(field));
        }
        return static_cast<std::size_t>(value.integer);
    }

    static std::vector<std::size_t> tuple_sizes(const Value& value, std::string_view field) {
        if (value.kind != Value::Kind::Tuple || value.items.empty() || value.items.size() > 4U) {
            throw std::runtime_error("invalid PyTorch tensor " + std::string(field));
        }
        std::vector<std::size_t> result;
        result.reserve(value.items.size());
        for (const Value& item : value.items) {
            result.push_back(positive_size(item, field));
        }
        return result;
    }

    void reduce() {
        if (stack_.size() < 2U) {
            throw std::runtime_error("truncated PyTorch pickle REDUCE");
        }
        Value arguments = std::move(stack_.back());
        stack_.pop_back();
        Value callable = std::move(stack_.back());
        stack_.pop_back();
        if (callable.kind != Value::Kind::Global ||
            arguments.kind != Value::Kind::Tuple) {
            throw std::runtime_error("unsupported PyTorch pickle REDUCE target");
        }
        if (callable.text == "collections OrderedDict") {
            if (!arguments.items.empty()) {
                throw std::runtime_error("non-empty OrderedDict constructor is unsupported");
            }
            push(Value::Kind::Dictionary);
            return;
        }
        if (callable.text != "torch._utils _rebuild_tensor_v2" ||
            arguments.items.size() != 6U ||
            arguments.items[0].kind != Value::Kind::Storage ||
            arguments.items[4].kind != Value::Kind::Boolean ||
            arguments.items[5].kind != Value::Kind::Dictionary) {
            throw std::runtime_error("unsupported PyTorch tensor reconstruction");
        }
        Value tensor;
        tensor.kind = Value::Kind::Tensor;
        tensor.text = arguments.items[0].text;
        tensor.storage_size = arguments.items[0].storage_size;
        tensor.storage_offset = positive_size(arguments.items[1], "storage offset");
        tensor.shape = tuple_sizes(arguments.items[2], "shape");
        tensor.strides = tuple_sizes(arguments.items[3], "strides");
        if (tensor.shape.size() != tensor.strides.size()) {
            throw std::runtime_error("PyTorch tensor shape/stride rank mismatch");
        }
        stack_.push_back(std::move(tensor));
    }

    void persistent_id() {
        if (stack_.empty()) {
            throw std::runtime_error("missing PyTorch persistent storage id");
        }
        Value id = std::move(stack_.back());
        stack_.pop_back();
        if (id.kind != Value::Kind::Tuple || id.items.size() != 5U ||
            id.items[0].kind != Value::Kind::String || id.items[0].text != "storage" ||
            id.items[1].kind != Value::Kind::Global ||
            id.items[1].text != "torch FloatStorage" ||
            id.items[2].kind != Value::Kind::String ||
            id.items[3].kind != Value::Kind::String || id.items[3].text != "cpu") {
            throw std::runtime_error("unsupported PyTorch persistent storage id");
        }
        Value storage;
        storage.kind = Value::Kind::Storage;
        storage.text = id.items[2].text;
        storage.storage_size = positive_size(id.items[4], "storage size");
        stack_.push_back(std::move(storage));
    }

    static void set_dictionary_item(Value& dictionary, Value key, Value value) {
        if (dictionary.kind != Value::Kind::Dictionary || key.kind != Value::Kind::String ||
            !dictionary.dictionary.emplace(std::move(key.text), std::move(value)).second) {
            throw std::runtime_error("invalid or duplicate PyTorch pickle dictionary key");
        }
    }

    void set_item() {
        if (stack_.size() < 3U) {
            throw std::runtime_error("truncated PyTorch pickle SETITEM");
        }
        Value value = std::move(stack_.back());
        stack_.pop_back();
        Value key = std::move(stack_.back());
        stack_.pop_back();
        set_dictionary_item(stack_.back(), std::move(key), std::move(value));
    }

    void set_items_from_mark() {
        const std::size_t mark = find_mark();
        if (mark == 0 || ((stack_.size() - mark - 1U) % 2U) != 0) {
            throw std::runtime_error("invalid PyTorch pickle SETITEMS");
        }
        Value& dictionary = stack_[mark - 1U];
        if (dictionary.kind != Value::Kind::Dictionary) {
            throw std::runtime_error("PyTorch pickle SETITEMS target is not a dictionary");
        }
        for (std::size_t index = mark + 1U; index < stack_.size(); index += 2U) {
            set_dictionary_item(dictionary, std::move(stack_[index]), std::move(stack_[index + 1U]));
        }
        stack_.resize(mark);
    }

    void new_object() {
        if (stack_.size() < 2U) {
            throw std::runtime_error("truncated PyTorch pickle NEWOBJ");
        }
        Value arguments = std::move(stack_.back());
        stack_.pop_back();
        Value callable = std::move(stack_.back());
        stack_.pop_back();
        if (callable.kind != Value::Kind::Global ||
            callable.text != "argparse Namespace" ||
            arguments.kind != Value::Kind::Tuple || !arguments.items.empty()) {
            throw std::runtime_error("unsupported PyTorch pickle object construction");
        }
        push(Value::Kind::Namespace);
    }

    void build_object() {
        if (stack_.size() < 2U) {
            throw std::runtime_error("truncated PyTorch pickle BUILD");
        }
        Value state = std::move(stack_.back());
        stack_.pop_back();
        Value& object = stack_.back();
        if (state.kind != Value::Kind::Dictionary) {
            throw std::runtime_error("unsupported PyTorch pickle BUILD object");
        }
        if (object.kind == Value::Kind::Namespace) {
            object.dictionary = std::move(state.dictionary);
        } else if (object.kind != Value::Kind::Dictionary) {
            throw std::runtime_error("unsupported PyTorch pickle BUILD target");
        }
    }

    std::string_view bytes_;
    std::size_t position_ = 0;
    std::vector<Value> stack_;
    std::map<std::uint32_t, Value> memo_;
};

inline std::map<std::string, TensorData> read_state_dict(
    const std::filesystem::path& path, std::string_view state_dict_key) {
    const auto archive = read_file(path);
    const auto files = read_stored_torch_zip(archive);
    const std::string* data_pickle_name = nullptr;
    for (const auto& file : files) {
        if (file.first.size() > 8U &&
            file.first.compare(file.first.size() - 8U, 8U, "data.pkl") == 0) {
            if (data_pickle_name != nullptr) {
                throw std::runtime_error("PyTorch ZIP contains multiple pickle roots");
            }
            data_pickle_name = &file.first;
        }
    }
    if (data_pickle_name == nullptr) {
        throw std::runtime_error("PyTorch ZIP is missing data.pkl");
    }
    const std::string prefix = data_pickle_name->substr(0, data_pickle_name->size() - 8U);
    const auto byteorder = files.find(prefix + "byteorder");
    if (byteorder == files.end() ||
        std::string(byteorder->second.begin(), byteorder->second.end()) != "little") {
        throw std::runtime_error("PyTorch checkpoint must use little-endian storage");
    }
    const auto version = files.find(prefix + "version");
    if (version == files.end() ||
        std::string(version->second.begin(), version->second.end()) != "3\n") {
        throw std::runtime_error("Unsupported PyTorch checkpoint serialization version");
    }
    const std::string pickle_bytes(
        files.at(*data_pickle_name).begin(), files.at(*data_pickle_name).end());
    if (pickle_bytes.size() > 1024U * 1024U) {
        throw std::runtime_error("PyTorch pickle metadata exceeds the 1 MiB limit");
    }
    PickleReader pickle(pickle_bytes);
    Value root = pickle.parse();
    if (root.kind != Value::Kind::Dictionary) {
        throw std::runtime_error("PyTorch checkpoint root must be a plain dictionary");
    }
    const auto state_entry = root.dictionary.find(std::string(state_dict_key));
    if (state_entry == root.dictionary.end() ||
        state_entry->second.kind != Value::Kind::Dictionary) {
        throw std::runtime_error("PyTorch checkpoint is missing the expected state dictionary");
    }

    std::map<std::string, TensorData> tensors;
    for (const auto& item : state_entry->second.dictionary) {
        const Value& tensor = item.second;
        if (tensor.kind != Value::Kind::Tensor || tensor.shape.empty() ||
            tensor.shape.size() != tensor.strides.size()) {
            throw std::runtime_error("unsupported state-dictionary value: " + item.first);
        }
        std::size_t count = 1;
        std::size_t maximum_index = tensor.storage_offset;
        if (maximum_index > 1000000U || tensor.storage_size > 1000000U) {
            throw std::runtime_error("PyTorch tensor storage exceeds parser limits");
        }
        for (std::size_t dimension = 0; dimension < tensor.shape.size(); ++dimension) {
            if (tensor.shape[dimension] == 0 ||
                count > 1000000U / tensor.shape[dimension] ||
                tensor.strides[dimension] > 1000000U ||
                (tensor.shape[dimension] - 1U) >
                    (1000000U - maximum_index) / std::max<std::size_t>(tensor.strides[dimension], 1U)) {
                throw std::runtime_error("PyTorch tensor shape/strides exceed parser limits");
            }
            count *= tensor.shape[dimension];
            maximum_index += (tensor.shape[dimension] - 1U) * tensor.strides[dimension];
        }
        if (tensor.storage_size == 0 || maximum_index >= tensor.storage_size) {
            throw std::runtime_error("PyTorch tensor references data outside its storage");
        }
        const auto storage = files.find(prefix + "data/" + tensor.text);
        if (storage == files.end() ||
            storage->second.size() != tensor.storage_size * sizeof(float)) {
            throw std::runtime_error("missing or malformed PyTorch FloatStorage: " + tensor.text);
        }
        TensorData decoded;
        decoded.shape = tensor.shape;
        decoded.values.resize(count);
        for (std::size_t output = 0; output < count; ++output) {
            std::size_t remainder = output;
            std::size_t source_index = tensor.storage_offset;
            for (std::size_t dimension = tensor.shape.size(); dimension > 0; --dimension) {
                const std::size_t axis = dimension - 1U;
                const std::size_t coordinate = remainder % tensor.shape[axis];
                remainder /= tensor.shape[axis];
                source_index += coordinate * tensor.strides[axis];
            }
            const std::size_t byte_offset = source_index * sizeof(float);
            const std::uint32_t bits =
                static_cast<std::uint32_t>(storage->second[byte_offset]) |
                (static_cast<std::uint32_t>(storage->second[byte_offset + 1U]) << 8U) |
                (static_cast<std::uint32_t>(storage->second[byte_offset + 2U]) << 16U) |
                (static_cast<std::uint32_t>(storage->second[byte_offset + 3U]) << 24U);
            decoded.values[output] = std::bit_cast<float>(bits);
            if (!std::isfinite(decoded.values[output])) {
                throw std::runtime_error("PyTorch tensor contains NaN or infinity: " + item.first);
            }
        }
        tensors.emplace(item.first, std::move(decoded));
    }
    return tensors;
}

}  // namespace safe_torch_checkpoint
