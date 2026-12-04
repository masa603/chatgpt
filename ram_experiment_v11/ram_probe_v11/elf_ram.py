"""Read ARM ELF32 symbols and check each selected model array is in writable SRAM."""

from pathlib import Path
import struct


def inspect_ram_elf(path,arrays):
    data=Path(path).read_bytes()
    if data[:6]!=b'\x7fELF\x01\x01':
        raise ValueError('ARMのリトルエンディアンELF32ではありません．')
    header=struct.unpack_from('<16sHHIIIIIHHHHHH',data)
    if header[2]!=40:
        raise ValueError('ELFのCPUがARMではありません．')
    start,entry_size,count=header[6],header[11],header[12]
    if entry_size<40 or start+entry_size*count>len(data):
        raise ValueError('ELFセクション表が不正です．')
    sections=[struct.unpack_from('<IIIIIIIIII',data,start+i*entry_size) for i in range(count)]
    symbols={}
    for section in sections:
        if section[1]!=2:continue
        if section[6]>=len(sections) or section[9]<16:
            raise ValueError('ELFシンボル表が不正です．')
        strings=sections[section[6]]
        names=data[strings[4]:strings[4]+strings[5]]
        for offset in range(section[4],section[4]+section[5],section[9]):
            name,value,size,info,other,index=struct.unpack_from('<IIIBBH',data,offset)
            end=names.find(b'\0',name)
            if end<0:continue
            text=names[name:end].decode('utf-8','replace')
            if index<len(sections) and info&15==1:
                symbols[text]=(value,size,sections[index][2])
    records=[]
    for array in arrays:
        symbol=f'_ZN9ram_model{len(array["name"])}{array["name"]}E'
        matches=[(name,values) for name,values in symbols.items()
                 if name==symbol or name.startswith(symbol+'.')]
        if len(matches)!=1:
            raise ValueError(f'配列シンボルを一意に確認できません：{array["name"]}')
        _,(address,size,flags)=matches[0]
        if size!=array['bytes']:
            raise ValueError(f'配列サイズが一致しません：{array["name"]}')
        if flags&3!=3 or address<0x20000000 or address+size>0x20008000:
            raise ValueError(f'配列が書き込み可能な32KB SRAM内にありません：{array["name"]}')
        records.append({'name':array['name'],'address_hex':f'0x{address:08x}','bytes':size,'writable_sram':True})
    return {'status':'PASS','scope':'ELF_LINKED_LAYOUT; NOT_A_DEVICE_EXECUTION_OR_STACK_MEASUREMENT',
            'model_array_bytes':sum(r['bytes'] for r in records),'arrays':records}
