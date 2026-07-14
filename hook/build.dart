import 'package:hooks/hooks.dart';
import 'package:code_assets/code_assets.dart';
import 'dart:io';

void main(List<String> args) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) {
      return;
    }

    _addSourceDependencies(output, input.packageRoot.resolve('native/'));
    _addSourceDependencies(
      output,
      input.packageRoot.resolve('third_party/llama.cpp/'),
    );

    final packageRoot = input.packageRoot.toFilePath();
    final nativeDir = input.packageRoot.resolve('native/').toFilePath();
    final buildDir = input.outputDirectoryShared
        .resolve('cmake_native/')
        .toFilePath();
    final libraryDir = input.outputDirectoryShared.resolve('lib/').toFilePath();
    final buildType = 'Release';

    Directory(buildDir).createSync(recursive: true);
    Directory(libraryDir).createSync(recursive: true);

    final configureArgs = <String>[
      '-S',
      nativeDir,
      '-B',
      buildDir,
      '-DCMAKE_BUILD_TYPE=$buildType',
      '-DDVE_OUTPUT_DIR=$libraryDir',
    ];

    final configureResult = await Process.run(
      'cmake',
      configureArgs,
      workingDirectory: packageRoot,
      runInShell: true,
    );
    if (configureResult.exitCode != 0) {
      throw StateError(
        'CMake configure failed:\n'
        '${configureResult.stdout}\n${configureResult.stderr}',
      );
    }

    final buildArgs = <String>[
      '--build',
      buildDir,
      '--config',
      buildType,
      '--target',
      'dart_vector_embedding',
      '--parallel',
      '${Platform.numberOfProcessors}',
    ];

    final buildResult = await Process.run(
      'cmake',
      buildArgs,
      workingDirectory: packageRoot,
      runInShell: true,
    );
    if (buildResult.exitCode != 0) {
      throw StateError(
        'CMake build failed:\n'
        '${buildResult.stdout}\n${buildResult.stderr}',
      );
    }

    final libraryFile = File(
      '$libraryDir${Platform.pathSeparator}${_sharedLibraryName(input.config.code.targetOS)}',
    );
    if (!libraryFile.existsSync()) {
      throw StateError(
        'Expected compiled library at ${libraryFile.path}, but it was not produced.',
      );
    }

    output.assets.code.add(
      CodeAsset(
        package: input.packageName,
        name: 'src/native_bindings.dart',
        linkMode: DynamicLoadingBundled(),
        file: libraryFile.absolute.uri,
      ),
    );
  });
}

void _addSourceDependencies(BuildOutputBuilder output, Uri directory) {
  output.dependencies.addAll(
    Directory.fromUri(directory)
        .listSync(recursive: true, followLinks: false)
        .whereType<File>()
        .map((file) => file.uri),
  );
}

String _sharedLibraryName(OS targetOS) {
  switch (targetOS) {
    case OS.macOS:
      return 'libdart_vector_embedding.dylib';
    case OS.linux:
      return 'libdart_vector_embedding.so';
    case OS.windows:
      return 'dart_vector_embedding.dll';
    default:
      throw UnsupportedError('Unsupported target OS: $targetOS');
  }
}
