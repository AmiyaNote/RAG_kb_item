# Bug 记录

## node_md_img: dict 解包拿到 key 而非 value

**文件**: `processor/import_processor/nodes/node_md_img.py:150`

**问题**:
```python
for img_file, img_path, context in imageScanResult:  # List[Dict]
```
`imageScanResult` 是字典列表，`for` 遍历出来的是 dict 对象，三元组解包拿到的是 dict 的三个 **key 字符串** `("img_file", "img_path", "context")`，不是 value。导致 `open("img_path", "rb")` 报 `FileNotFoundError`。

**修复**:
```python
for item in imageScanResult:
    img_file = item["img_file"]
    img_path = item["img_path"]
    context = item["context"]
```
