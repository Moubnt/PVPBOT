"""Build and round-trip the single-field special pool edition using WitchyBND."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

BASE = '9b677f613a88a345ec988ad14baff1b8ad938347ed80773a8a747dd73d7bb348'
GOODS = 'EquipParamGoods.param'
FLAGS = ('enable_live','enable_gray','enable_white','enable_black','enable_multi',
         'disable_offline','isEquip','isConsume')

def replace_table(bundle, original, changed):
    """Preserve the full BND4 byte layout. Only re-compress its standard ER DCX envelope."""
    import zstandard
    from Cryptodome.Cipher import AES
    from Cryptodome.Util.Padding import pad,unpad
    # Public ER regulation file format, SoulsFormats RegulationDecryptor.cs.
    key=bytes.fromhex('99bffc366a6bc8c6f5827d093602d676c42892a01c207fb024d3af4e493fef99')
    data=bundle.read_bytes()
    iv=data[:16]
    dcx=unpad(AES.new(key,AES.MODE_CBC,iv).decrypt(data[16:]),16)
    payload=dcx.index(b'DCA\0')+8
    sizes=dcx.index(b'DCS\0')+4
    unpacked,packed=struct.unpack_from('>II',dcx,sizes)
    if dcx[40:44]!=b'ZSTD' or any(dcx[payload+packed:]):
        raise ValueError('未知的压缩数据布局')
    body=zstandard.ZstdDecompressor().decompress(dcx[payload:payload+packed],max_output_size=unpacked)
    if not body.startswith(b'BND4') or len(body)!=unpacked or body.count(original)!=1:
        raise ValueError('归档中物品表未唯一匹配')
    body=body.replace(original,bytes(changed),1)
    prior=zstandard.get_frame_parameters(dcx[payload:])
    window_log=prior.window_size.bit_length()-1
    if 1<<window_log!=prior.window_size:raise ValueError('未支持的原版 Zstandard 窗口大小')
    params=zstandard.ZstdCompressionParameters.from_level(dcx[48],window_log=window_log,
            write_content_size=0,write_checksum=int(prior.has_checksum))
    frame=zstandard.ZstdCompressor(compression_params=params).compress(body)
    current=zstandard.get_frame_parameters(frame)
    if any(getattr(current,k)!=getattr(prior,k) for k in ('window_size','content_size','has_checksum','dict_id')):
        raise ValueError('压缩帧参数与原版不同')
    header=bytearray(dcx[:payload])
    struct.pack_into('>I',header,sizes+4,len(frame))
    new=bytes(header)+frame
    new+=bytes((-len(new))%16)
    bundle.write_bytes(iv+AES.new(key,AES.MODE_CBC,iv).encrypt(pad(new,16)))

def build(source, witchy, output):
    if sha256(source.read_bytes()).hexdigest()!=BASE:
        raise ValueError('仅支持已核验的 2.0.3 参数包')
    def convert(path):
        subprocess.run([str(witchy),'-p',str(path)],check=True)
    with tempfile.TemporaryDirectory(prefix='pvpbot-practice-pool-') as tmp:
        work=Path(tmp)
        bundle=work/'regulation.bin'
        shutil.copyfile(source,bundle)
        convert(bundle)
        folder=work/'regulation-bin'
        original={p.name:p.read_bytes() for p in folder.glob('*.param')}
        goods=folder/GOODS
        convert(goods)
        rows={int(r.get('id')):r.attrib for r in ET.parse(str(goods)+'.xml').iter('row')}
        raw=original[GOODS]
        count=struct.unpack_from('<H',raw,10)[0]
        offsets=dict(struct.unpack_from('<i4xQ',raw,64+i*24) for i in range(count))
        if rows.keys()!=offsets.keys() or rows[820]['name']!='Boiled Crab' or rows[820]['isConsume']!='1':
            raise ValueError('未识别煮熟螃蟹参数')
        if not all(raw[offsets[i]+72]==sum(int(row[k])<<j for j,k in enumerate(FLAGS))
                   for i,row in rows.items()):
            raise ValueError('物品消耗位与完整物品表不符')
        byte=offsets[820]+72
        changed=bytearray(raw)
        changed[byte] &= 0x7f
        replace_table(bundle,raw,changed)
        verify=work/'verify'
        verify.mkdir()
        shutil.copyfile(bundle,verify/bundle.name)
        convert(verify/bundle.name)
        after={p.name:p.read_bytes() for p in (verify/folder.name).glob('*.param')}
        if after.keys()!=original.keys() or any(b!=(changed if name==GOODS else original[name])
                                                for name,b in after.items()):
            raise ValueError('重新解包存在额外字段变化')
        final_goods=verify/folder.name/GOODS
        convert(final_goods)
        updated={int(r.get('id')):r.attrib for r in ET.parse(str(final_goods)+'.xml').iter('row')}
        rows[820]['isConsume']='0'
        if rows!=updated:raise ValueError('解包物品字段核验失败')
        result=dict(base_sha256=BASE,table_sha256=sha256(bundle.read_bytes()).hexdigest(),
                    parameter_tables=len(original),goods_rows=count,changed_table=GOODS,
                    row=820,field='isConsume',before=1,after=0,changed_byte=byte,
                    byte_before=raw[byte],byte_after=changed[byte],changed_bits=1)
        output.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(bundle,output/bundle.name)
        (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','witchy','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.source.resolve(strict=True),a.witchy.resolve(strict=True),a.output.resolve())
