// Change these two settings and Verify one condition at a time.
#ifndef RAM_H
#define RAM_H 40
#endif
#ifndef RAM_CSR
#define RAM_CSR 0  // 0=Dense, 1=pruning+CSR
#endif

#include <Arduino.h>
#include <cmath>
#include "ram_model_v11.h"

#if !defined(ARDUINO_ARCH_RENESAS_UNO) && !defined(RAM_HOST_TEST)
#error "Select Arduino UNO R4 WiFi."
#endif
#if defined(__GNUC__)
#define RAM_NOINLINE __attribute__((noinline,noclone))
#else
#define RAM_NOINLINE
#endif

// Explicit declarations also support Arduino's sketch prototype generator.
void modelPredict(float *input,float *output);
uint32_t timeGroup(int group,double &checksum);

struct RAMBlock { uint8_t *address; size_t bytes; };
#define RAM_BLOCK(name) {reinterpret_cast<uint8_t *>(ram_model::name), sizeof(ram_model::name)}
RAMBlock modelBlocks[]={
#if RAM_CSR == 0
  RAM_BLOCK(weight_1),RAM_BLOCK(bias_1),
  RAM_BLOCK(weight_2),RAM_BLOCK(bias_2),
  RAM_BLOCK(weight_3),RAM_BLOCK(bias_3)
#else
  RAM_BLOCK(values_1),RAM_BLOCK(columns_1),RAM_BLOCK(rows_1),RAM_BLOCK(bias_1),
  RAM_BLOCK(values_2),RAM_BLOCK(columns_2),RAM_BLOCK(rows_2),RAM_BLOCK(bias_2),
  RAM_BLOCK(values_3),RAM_BLOCK(columns_3),RAM_BLOCK(rows_3),RAM_BLOCK(bias_3)
#endif
};
bool ramReady=false;

#if RAM_CSR == 0
RAM_NOINLINE void modelPredict(float *input,float *output) {
  ram_model::DenseModel &m=ram_model::MODEL;
  float first[100],second[100];
  for(int r=0;r<m.hidden;r++) {
    float value=m.b1[r];
    for(int c=0;c<3;c++) value+=m.w1[r*3+c]*input[c];
    first[r]=value>0.0f?value:0.0f;
  }
  for(int r=0;r<m.hidden;r++) {
    float value=m.b2[r];
    for(int c=0;c<m.hidden;c++) value+=m.w2[r*m.hidden+c]*first[c];
    second[r]=value>0.0f?value:0.0f;
  }
  for(int r=0;r<3;r++) {
    float value=m.b3[r];
    for(int c=0;c<m.hidden;c++) value+=m.w3[r*m.hidden+c]*second[c];
    output[r]=value;
  }
}
#else
void sparseLayer(ram_model::SparseLayer &layer,float *input,float *output,bool relu) {
  for(int r=0;r<layer.rows;r++) {
    float value=layer.bias[r];
    for(uint16_t k=layer.row[r];k<layer.row[r+1];k++)
      value+=layer.values[k]*input[layer.col[k]];
    output[r]=(relu&&value<0)?0:value;
  }
}
RAM_NOINLINE void modelPredict(float *input,float *output) {
  ram_model::SparseModel &m=ram_model::MODEL;
  float first[100],second[100];
  sparseLayer(m.layers[0],input,first,true);
  sparseLayer(m.layers[1],first,second,true);
  sparseLayer(m.layers[2],second,output,false);
}
#endif

bool prepareRAM() {
  bool valid=true;
  size_t total=0;
  Serial.println("array,address_hex,bytes");
  for(size_t i=0;i<sizeof(modelBlocks)/sizeof(modelBlocks[0]);i++) {
    RAMBlock &block=modelBlocks[i];
    uintptr_t address=reinterpret_cast<uintptr_t>(block.address);
    Serial.print(i);Serial.print(',');
    Serial.print(static_cast<unsigned long>(address),HEX);Serial.print(',');
    Serial.println(block.bytes);
#ifndef RAM_HOST_TEST
    if(address<0x20000000UL || address>=0x20008000UL ||
       block.bytes>0x20008000UL-address) valid=false;
#endif
    total+=block.bytes;
  }
  if(total!=ram_model::MODEL_ARRAY_BYTES) valid=false;
  if(!valid) return false;
  // One startup read/write pass retains writable storage; outside the timer.
  // Normal inference uses ordinary float reads, with no per-weight I/O qualifier.
  for(size_t i=0;i<sizeof(modelBlocks)/sizeof(modelBlocks[0]);i++) {
    volatile uint8_t *bytes=modelBlocks[i].address;
    for(size_t k=0;k<modelBlocks[i].bytes;k++) {
      uint8_t value=bytes[k];bytes[k]=value;
    }
  }
  return true;
}

int rgb8(float value) {
  if(value<0)value=0;if(value>1)value=1;
  return static_cast<int>(value*255.0+0.5);
}

bool replaySavedInput() {
  if(!ramReady) {Serial.println("REPLAY REFUSED: RAM CHECK FAILED");return false;}
  uint8_t pixels[9][3];double mse=0;bool matching=true;
  for(int point=0;point<9;point++) {
    float output[3];modelPredict(ram_fixture::inputs[point],output);
    for(int c=0;c<3;c++) {
      if(!std::isfinite(output[c])) {Serial.println("NONFINITE OUTPUT");return false;}
      pixels[point][c]=rgb8(output[c]);
      matching=matching && pixels[point][c]==ram_fixture::expected[point][c];
      int error=static_cast<int>(pixels[point][c])-ram_fixture::target[point][c];
      mse+=static_cast<double>(error)*error/27.0;
    }
  }
  Serial.println("========== RAM SAVED INPUT REPLAY START ==========");
  Serial.println("INPUT_SOURCE=ARCHIVED_REAL9; NO_NEW_SENSOR_CAPTURE");
  Serial.print("H=");Serial.println(RAM_H);
  Serial.print("FORMAT=");Serial.println(RAM_CSR?"CSR":"DENSE");
  Serial.print("RGB8_MATCH_FROZEN_REFERENCE=");Serial.println(matching?"PASS":"FAIL");
  Serial.print("MSE_SAVED_INPUT9=");Serial.println(mse,6);
  Serial.println("---------- PPM START ----------");
  Serial.println("P3\n3 3\n255");
  for(int point=0;point<9;point++) {
    for(int c=0;c<3;c++) {Serial.print(pixels[point][c]);Serial.print(' ');}
    if(point%3==2)Serial.println();
  }
  Serial.println("----------- PPM END -----------");
  Serial.println("=========== RAM SAVED INPUT REPLAY END ===========");
  return matching;
}

RAM_NOINLINE uint32_t timeGroup(int group,double &checksum) {
  float output[3];checksum=0;
  uint32_t begin=static_cast<uint32_t>(micros());
  for(int call=0;call<100;call++) {
    int point=(group*100+call)%9;
    modelPredict(ram_fixture::inputs[point],output);
    checksum+=output[0]+output[1]+output[2];
  }
  return static_cast<uint32_t>(micros())-begin;
}

void runBenchmark() {
  if(!replaySavedInput()) {Serial.println("BENCHMARK REFUSED");return;}
  float output[3];double warmup=0;
  for(int i=0;i<10;i++) {
    modelPredict(ram_fixture::inputs[i%9],output);
    warmup+=output[0]+output[1]+output[2];
  }
  Serial.println("========== RAM SINGLE MODEL BENCHMARK START ==========");
  Serial.println("FIRMWARE=RAM_PROBE_V11; MODEL_STORAGE=MUTABLE_RAM");
  Serial.println("INPUT_SOURCE=ARCHIVED_REAL9; NO_NEW_SENSOR_CAPTURE");
  Serial.print("H=");Serial.println(RAM_H);
  Serial.print("FORMAT=");Serial.println(RAM_CSR?"CSR":"DENSE");
  Serial.println("WARMUP_CALLS=10; CALLS_PER_GROUP=100; GROUPS=5");
  Serial.println("TIMING_SCOPE=INPUT_SELECTION_PREDICTION_CHECKSUM; SINGLE_CONDITION_FIRMWARE");
  Serial.println("SENSOR_SERIAL_MSE_AND_RAM_PREPARATION_EXCLUDED_FROM_TIMER");
  Serial.print("WARMUP_CHECKSUM=");Serial.println(warmup,8);
  Serial.println("group,total_us,us_per_inference,checksum");
  double sum=0,squares=0;
  for(int group=0;group<5;group++) {
    double checksum=0;uint32_t elapsed=timeGroup(group,checksum);
    double per=elapsed/100.0;sum+=per;squares+=per*per;
    Serial.print(group+1);Serial.print(',');Serial.print(elapsed);Serial.print(',');
    Serial.print(per,4);Serial.print(',');Serial.println(checksum,8);
  }
  double variance=(squares-sum*sum/5.0)/4.0;
  if(variance<0)variance=0;
  Serial.print("MEAN_US=");Serial.println(sum/5.0,4);
  Serial.print("SAMPLE_SD_US=");Serial.println(std::sqrt(variance),4);
  Serial.println("STACK_PEAK=NOT_MEASURED");
  Serial.println("=========== RAM SINGLE MODEL BENCHMARK END ===========");
}

void printInfo() {
  Serial.println("FIRMWARE=RAM_PROBE_V11");
  Serial.print("COMPILER=");Serial.println(__VERSION__);
  Serial.print("F_CPU_HZ=");Serial.println(F_CPU);
  Serial.println("MODEL_STORAGE=MUTABLE_RAM; ONE_MODEL_PER_BUILD");
  Serial.print("H=");Serial.println(RAM_H);
  Serial.print("FORMAT=");Serial.println(RAM_CSR?"CSR":"DENSE");
  Serial.print("FROZEN_V10_MODEL_SOURCE_SHA256=");Serial.println(ram_model::MODEL_SOURCE_SHA256);
  Serial.print("THRESHOLD=");Serial.println(static_cast<double>(RAM_THRESHOLD),17);
  Serial.print("MODEL_ARRAY_BYTES=");Serial.println(ram_model::MODEL_ARRAY_BYTES);
  Serial.println("DECLARED_LOCAL_WORK_ARRAY_BYTES=800; STACK_PEAK=NOT_MEASURED");
  ramReady=prepareRAM();
#ifdef RAM_HOST_TEST
  Serial.println("ADDRESS_SCOPE=HOST_SIMULATION; NO_ARDUINO_RAM_MEASUREMENT");
#else
  Serial.print("RAM_ADDRESS_CHECK=");Serial.println(ramReady?"PASS":"FAIL");
#endif
  if(ramReady)replaySavedInput();
  Serial.println("i: info, r: saved-input replay, t: timing");
}

void setup() {Serial.begin(9600);delay(1000);printInfo();}
void loop() {
  if(!Serial.available())return;
  char command=Serial.read();
  if(command=='i'||command=='I')printInfo();
  else if(command=='r'||command=='R')replaySavedInput();
  else if(command=='t'||command=='T')runBenchmark();
}
